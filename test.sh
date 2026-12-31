for f in 1 2 3 4; do
  for o in 0 1; do
    QWEN36_MTP_FUSION=$f QWEN36_MTP_EH_ORDER=$o \
      ./runq36_vk ../../ggufs/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
      -q 1 -e auto -c 2000 -t 0 -n 16 --mtp 1 -i "Explain how Vulkan memory barriers work." 2>&1 | grep "MTP shadow"
  done
done