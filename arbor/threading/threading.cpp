#include <optional>
#include <stdexcept>

#include <arbor/assert.hpp>
#include <arbor/util/scope_exit.hpp>
#include <thread>

#include "threading/threading.hpp"
#include "affinity.hpp"

using namespace arb::threading::impl;
using namespace arb::threading;
using namespace arb;

task notification_queue::try_pop(int priority) {
    arb_assert(priority < (int)q_tasks_.size());
    lock q_lock{q_mutex_, std::try_to_lock};

    if (q_lock) {
        auto& q = q_tasks_.at(priority);
        if (!q.empty()) {
            auto tsk = std::move(q.front());
            q.pop_front();
            return tsk;
        }
    }

    return {};
}

task notification_queue::pop(int& priority) {
    lock q_lock{q_mutex_};

    while (empty() && !quit_) {
        q_tasks_available_.wait(q_lock);
    }
    for (int pri = n_priority-1; pri>=0; --pri) {
        auto& q = q_tasks_.at(pri);
        if (!q.empty()) {
            auto res = std::move(q.front());
            q.pop_front();
            priority = pri;
            return res;
        }
    }
    return {};
}

bool notification_queue::try_push(task& tsk, int priority) {
    arb_assert(priority < (int)q_tasks_.size());
    {
        lock q_lock{q_mutex_, std::try_to_lock};
        if (!q_lock) return false;
        q_tasks_.at(priority).push_front(std::move(tsk));
        tsk = {};
    }
    q_tasks_available_.notify_all();
    return true;
}

void notification_queue::push(task&& tsk, int priority) {
    arb_assert(priority < (int)q_tasks_.size());
    {
        lock q_lock{q_mutex_};
        q_tasks_.at(priority).push_front(std::move(tsk));
    }
    q_tasks_available_.notify_all();
}

void notification_queue::quit() {
    {
        lock q_lock{q_mutex_};
        quit_ = true;
    }
    q_tasks_available_.notify_all();
}

bool notification_queue::empty() {
    for(const auto& q: q_tasks_) {
        if (!q.empty()) return false;
    }
    return true;
}

void task_system::run(task tsk, int priority) {
    arb_assert(tsk);
    auto guard = util::on_scope_exit([pri = current_task_priority_] { current_task_priority_ = pri; });

    current_task_priority_ = priority;
    tsk();
}

void task_system::run_tasks_loop(int index) {
    auto guard = util::on_scope_exit([] { current_task_queue_ = nil; });
    current_task_queue_ = index;
    if (bind_) set_affinity(index, count_, affinity_kind::thread);
    while (true) {
        task tsk;
        int priority = -1;
        // Loop over the levels of priority starting from highest to lowest
        for (int pri = n_priority-1; pri>=0; --pri) {
            // Loop over the threads trying to pop a task of the requested priority.
            for (unsigned n = 0; n<count_; ++n) {
                tsk = q_[(index + n) % count_].try_pop(pri);
                if (tsk) break;
            }
            if (tsk) break;
        }
        // If a task can not be acquired, force a pop from the queue. This is a blocking action.
        if (!tsk) tsk = q_[index].pop(priority);
        if (!tsk) break;

        run(std::move(tsk), priority);
    }
}

void task_system::try_run_task(int lowest_priority) {
    unsigned i = current_task_queue_+1==0? 0: current_task_queue_;
    arb_assert(i>=0 && i<count_);

    // Loop over the levels of priority starting from highest to lowest_priority
    for (int pri = n_priority-1; pri>=lowest_priority; --pri) {
        // Loop over the threads trying to pop a task of the requested priority.
        for (unsigned n = 0; n != count_; n++) {
            if (auto ptsk = q_[(i + n) % count_].try_pop(pri)) {
                run(std::move(ptsk), pri);
                return;
            }
        }
    }
}

thread_local int task_system::current_task_priority_ = -1;
thread_local unsigned task_system::current_task_queue_ = task_system::nil;

// Default construct with one thread.
task_system::task_system(): task_system(1) {}

task_system::task_system(int nthreads, bool bind):
    count_(nthreads),
    bind_(bind),
    q_(nthreads) {
    if (nthreads <= 0)
        throw std::runtime_error("Non-positive number of threads in thread pool");

    for (unsigned p = 0; p<n_priority; ++p) {
        index_[p] = 0;
    }

    // Main thread
    auto tid = std::this_thread::get_id();
    thread_ids_[tid] = 0;
    current_task_queue_ = 0;

    // Bind the master thread
    if (bind_) set_affinity(0, count_, affinity_kind::thread);

    for (unsigned i = 1; i < count_; i++) {
        threads_.emplace_back([this, i]{run_tasks_loop(i);});
        tid = threads_.back().get_id();
        thread_ids_[tid] = i;
    }
}

task_system::~task_system() {
    current_task_priority_ = -1;
    current_task_queue_ = nil;
    for (auto& e: q_) e.quit();
    for (auto& e: threads_) e.join();
}

void task_system::async(task tsk, int priority) {
    if (priority>=n_priority) {
        run(std::move(tsk), priority);
    }
    else {
        arb_assert(priority < (int)index_.size());
        auto i = index_[priority]++;
        for (unsigned n = 0; n != count_; n++) {
            if (q_[(i + n) % count_].try_push(tsk, priority)) return;
        }
        q_[i % count_].push(std::move(tsk), priority);
    }
}

std::unordered_map<std::thread::id, std::size_t> task_system::get_thread_ids() const {
    return thread_ids_;
};

std::optional<std::size_t> task_system::get_current_thread_id() const {
    const auto it = thread_ids_.find(std::this_thread::get_id());
    if(it != thread_ids_.end()) return it->second;
    return std::nullopt;
}
