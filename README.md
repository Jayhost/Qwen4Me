# Qwen4Me
Simple Inference engine for Qwen3 / Qwen4 using Vulkan. Multi-GPU + Web Harness (AMD RX 580 focus)

On RX 6600 I use this to start.
QWEN36_CPU_MISS=1 QWEN36_NO_STAGED=1 \
  QWEN_VK_GTT_BUDGET_MB=11200 QWEN36_EXPERT_CACHE_MB=2100 \
  ./runq36_vk ../../ggufs/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  -q 1 -e auto -c 32000 -t 0.0 --serve --host 0.0.0.0 --port 8080

  which requires changing the GTT budget in Linux to 12gb+ 

. build.sh on linux to build. Cygwin on windows should be fine. I will add batch script. 
