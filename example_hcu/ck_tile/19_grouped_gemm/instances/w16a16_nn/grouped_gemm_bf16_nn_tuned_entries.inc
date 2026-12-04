// Generated from qualified BF16 NN benchmark results by emit_bf16_nn_schedules.py.
        {5006, 48, 256, 4096, 1536, Schedule::single_m_direct},
        {6113, 32, 16, 1024, 2048, Schedule::last_n_split_k},
        {5019, 64, 64, 2048, 4096, Schedule::half_m_direct},
        {7072, 8, 16384, 4096, 7168, Schedule::serpentine_four_stage},
        {5008, 96, 1, 6144, 7168, Schedule::single_row_batches},
