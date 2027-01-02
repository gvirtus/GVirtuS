#!/bin/bash
# Starts a private Ollama on one path, measures it with bench.py, and stops it:
#
#     measure.sh PATH MODEL OUT [arguments of bench.py]
#
# PATH is cpu (no accelerator), native (the GPU named by GPU, without GVirtuS), or the NAME of a server of
# server.sh, whose configuration is ROOT/work/NAME.json on this machine. LABEL renames the path in the record.
# GPU_SAMPLING=1 lets the GPU choose the tokens: otherwise the scores of all the words of the vocabulary travel to the
# client for each token. PROMPT_CACHE=0 does not keep the conversations that end, whose state is otherwise copied from
# the GPU to the client when another begins. FIT_TARGET is the memory of the GPU, in MiB, that llama.cpp leaves free (1024 if not given).
# Another Ollama of this machine is not touched: this one has its own port (PORT), home and models.
ROOT=${ROOT:-$HOME/gvirtus-ollama}; W=$ROOT/work; path=$1 model=$2 out=$3; shift 3
here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p $W $ROOT/home "$(dirname $out)"
export HOME=$ROOT/home OLLAMA_MODELS=$ROOT/models OLLAMA_HOST=127.0.0.1:${PORT:-11601} OLLAMA_NUM_PARALLEL=4
export OLLAMA_NO_CLOUD=1 OLLAMA_LLM_LIBRARY=cuda_v12 CUDA_DEVICE_ORDER=PCI_BUS_ID run=
[ -z "$GPU_SAMPLING" ] || export LLAMA_ARG_BACKEND_SAMPLING=1
[ -z "$PROMPT_CACHE" ] || export LLAMA_ARG_CACHE_RAM=$PROMPT_CACHE
[ -z "$FIT_TARGET" ] || export LLAMA_ARG_FIT_TARGET=$FIT_TARGET
case $path in
cpu)
    # Without the last, Ollama finds the GPU through Vulkan.
    export CUDA_VISIBLE_DEVICES=-1 OLLAMA_LLM_LIBRARY=cpu GGML_VK_VISIBLE_DEVICES=-1;;
native) export CUDA_VISIBLE_DEVICES=${GPU:-0};;
*) export GVIRTUS_CONFIG=$W/$path.json; unset CUDA_VISIBLE_DEVICES; run=$ROOT/inst/bin/gvirtus-run;;
esac
log=$W/ollama.${LABEL:-$path}.${model//:/-}.log
rm -f $log  # the one of an earlier pass must not be taken for that of this start
$run $ROOT/ollama/bin/ollama serve > $log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null' EXIT
for _ in $(seq 120); do grep -qs "inference compute" $log && break; sleep 0.25; done
if [ $path = cpu ] && grep "inference compute" $log | grep -qv "library=cpu"; then
    echo "cpu: Ollama found a GPU, see $log" >&2; exit 1
fi
if [ $path != cpu ] && ! grep -q "inference compute.*library=CUDA" $log; then
    echo "$path: Ollama found no GPU, see $log" >&2; exit 1
fi
python3 $here/bench.py --url http://$OLLAMA_HOST --model $model --label ${LABEL:-$path} --out $out "$@"
