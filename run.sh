printf "\n=== DECODE8 ===\n" && \
sed -n '80,255p' qwen4_shaders_batch_quant.hpp && \
printf "\n=== GEMM16_B36 ===\n" && \
grep -rnA 18 "static void gemm16_b36\|gemm16_b36(" qwen4_forward.cpp | head -n 28