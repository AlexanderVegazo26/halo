halo_add_test(test_model
  SOURCES test_gguf.cpp test_gguf_fuzz.cpp test_gguf_budget.cpp test_model_synth.cpp test_model_tiny.cpp test_model_real.cpp test_qwen4.cpp
  LIBS halo_model)
