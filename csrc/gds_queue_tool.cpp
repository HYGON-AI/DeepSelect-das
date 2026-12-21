#include <hsa/hsa_api_trace.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

struct QueueRecord {
    uint64_t handle;
    uint64_t agent;
    size_t allocated = 0;
    bool cooperative = false;
};

struct AgentRecord {
    uint64_t owner;
    size_t bytes;
};

std::mutex queue_mutex;
std::unordered_map<uint64_t, QueueRecord> queues;
std::unordered_map<uint64_t, AgentRecord> agents;
decltype(hsa_ext_setup_gds_env)* allocate_gds;
decltype(hsa_queue_create)* create_queue;
decltype(hsa_ext_queue_create)* create_ext_queue;
decltype(hsa_queue_destroy)* destroy_queue;

hsa_status_t allocate(QueueRecord& queue, size_t bytes) {
    if (queue.allocated >= bytes)
        return HSA_STATUS_SUCCESS;
    const auto status = allocate_gds(queue.handle, bytes);
    const int allocation_errno = errno;
    if (status != HSA_STATUS_SUCCESS || std::getenv("DEEP_SELECT_GDS_TRACE"))
        std::fprintf(stderr, "DeepSelect: GDS handle=0x%llx bytes=%zu status=0x%x errno=%d\n",
                     static_cast<unsigned long long>(queue.handle), bytes,
                     unsigned(status), status == HSA_STATUS_SUCCESS ? 0 : allocation_errno);
    if (status == HSA_STATUS_SUCCESS)
        queue.allocated = bytes;
    return status;
}

hsa_status_t record_queue(const hsa_queue_t* queue, hsa_agent_t agent,
                          hsa_queue_type32_t requested_type) {
    std::lock_guard<std::mutex> lock(queue_mutex);
    auto [entry, inserted] = queues.try_emplace(queue->id, QueueRecord{queue->queue_id, agent.handle});
    entry->second.cooperative |= requested_type == HSA_QUEUE_TYPE_COOPERATIVE;
    if (inserted && std::getenv("DEEP_SELECT_GDS_TRACE"))
        std::fprintf(stderr, "DeepSelect: queue id=%llu handle=0x%llx type=%u\n",
                     static_cast<unsigned long long>(queue->id),
                     static_cast<unsigned long long>(queue->queue_id), unsigned(queue->type));
    const auto request = agents.find(agent.handle);
    if (request != agents.end() && entry->second.cooperative) {
        const auto status = allocate(entry->second, request->second.bytes);
        if (status != HSA_STATUS_SUCCESS) {
            std::fprintf(stderr, "DeepSelect: GDS setup for a new queue failed, status=0x%x\n", unsigned(status));
            return status;
        }
    }
    return HSA_STATUS_SUCCESS;
}

void register_queue(const hsa_queue_t* queue, hsa_agent_t agent, void*) {
    record_queue(queue, agent, queue->type);
}

hsa_status_t trace_destroy(hsa_queue_t* queue) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex);
        const auto entry = queues.find(queue->id);
        if (entry != queues.end()) {
            const auto owner = agents.find(entry->second.agent);
            if (owner != agents.end() && owner->second.owner == queue->id)
                agents.erase(owner);
            queues.erase(entry);
        }
    }
    return destroy_queue(queue);
}

hsa_status_t finish_queue(hsa_status_t status, hsa_agent_t agent,
                          hsa_queue_type32_t requested_type, hsa_queue_t** queue) {
    if (status != HSA_STATUS_SUCCESS)
        return status;
    const auto recorded = record_queue(*queue, agent, requested_type);
    if (recorded != HSA_STATUS_SUCCESS) {
        trace_destroy(*queue);
        *queue = nullptr;
    }
    return recorded;
}

hsa_status_t trace_queue(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
    void (*callback)(hsa_status_t, hsa_queue_t*, void*), void* data,
    uint32_t private_size, uint32_t group_size, hsa_queue_t** queue) {
    if (std::getenv("DEEP_SELECT_GDS_TRACE"))
        std::fprintf(stderr, "DeepSelect: create queue requested type=%u\n", unsigned(type));
    const auto status = create_queue(agent, size, type, callback, data, private_size, group_size, queue);
    return finish_queue(status, agent, type, queue);
}

hsa_status_t trace_ext_queue(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
    uint32_t pipe, void (*callback)(hsa_status_t, hsa_queue_t*, void*), void* data,
    uint32_t private_size, uint32_t group_size, hsa_queue_t** queue) {
    if (std::getenv("DEEP_SELECT_GDS_TRACE"))
        std::fprintf(stderr, "DeepSelect: create ext queue requested type=%u pipe=%u\n",
                     unsigned(type), pipe);
    const auto status = create_ext_queue(agent, size, type, pipe, callback, data, private_size, group_size, queue);
    return finish_queue(status, agent, type, queue);
}

}

extern "C" bool OnLoad(HsaApiTable* table, uint64_t, uint64_t, const char* const*) {
    auto* extension = reinterpret_cast<GpuExtTable*>(table->amd_ext_);
    allocate_gds = extension->hsa_ext_setup_gds_env_fn;
    if (!allocate_gds || !extension->hsa_ext_queue_create_fn || !table->core_->hsa_queue_create_fn)
        return false;
    if (extension->hsa_ext_runtime_queue_create_register_fn(register_queue, nullptr) != HSA_STATUS_SUCCESS)
        return false;
    destroy_queue = table->core_->hsa_queue_destroy_fn;
    table->core_->hsa_queue_destroy_fn = trace_destroy;
    create_queue = table->core_->hsa_queue_create_fn;
    table->core_->hsa_queue_create_fn = trace_queue;
    create_ext_queue = extension->hsa_ext_queue_create_fn;
    extension->hsa_ext_queue_create_fn = trace_ext_queue;
    return true;
}

extern "C" unsigned deep_select_gds_prepare(uint64_t identity, size_t bytes) {
    std::lock_guard<std::mutex> lock(queue_mutex);
    const auto owner_queue = queues.find(identity);
    if (owner_queue == queues.end())
        return HSA_STATUS_ERROR_INVALID_QUEUE;
    if (bytes == 0 || bytes > 64 * 1024)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    const uint64_t agent = owner_queue->second.agent;
    const auto request = agents.find(agent);
    if (request != agents.end() && request->second.owner != identity) {
        std::fprintf(stderr, "DeepSelect: GDS modes require one stream queue per device\n");
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
    agents[agent] = AgentRecord{identity, bytes};
    for (auto& entry : queues) {
        if (entry.second.agent == agent && entry.second.cooperative) {
            const auto status = allocate(entry.second, bytes);
            if (status != HSA_STATUS_SUCCESS)
                return status;
        }
    }
    return HSA_STATUS_SUCCESS;
}
