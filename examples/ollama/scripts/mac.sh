#!/bin/bash
# The measurements on a Mac with Apple silicon:
#
#     mac.sh cpu|metal                        Ollama for macOS, on the processor and on the GPU of the Mac
#     mac.sh remote ADDRESS PORT LABEL GPU    Ollama for Linux in the container, on the GPU of a server of GVirtuS that
#                                             encrypts; KEY is the file with the key of the server
#
# ROOT holds models/ (pulled with OLLAMA_MODELS=$ROOT/models) and work/. PASSES, MODELS: as the names say.
# The server of Ollama that the Mac may already run on port 11434 is not touched.
ROOT=${ROOT:-$HOME/gvirtus-ollama}; W=$ROOT/work; PORT=${PORT:-11601}; here=$(cd "$(dirname "$0")/.." && pwd)
OUT=$here/data/raw/mac; MODELS=${MODELS:-qwen2.5:1.5b qwen2.5:7b}; mkdir -p $W $ROOT/home $OUT
ready() { for _ in $(seq 120); do curl -s http://127.0.0.1:$PORT/api/version > /dev/null && return; sleep 0.5; done; exit 1; }
bench() {  # LABEL GPU MODEL PASS [arguments]
    local out=$OUT/$1.${3/:/-}.$4.json label=$1 gpu=$2 model=$3 pass=$4; shift 4
    python3 $here/bench.py --url http://127.0.0.1:$PORT --system mac --label $label --gpu $gpu --model $model \
        --rounds 3 --first-round $((5 * pass - 4)) --out $out "$@"
}
case $1 in
cpu|metal)
    HOME=$ROOT/home OLLAMA_MODELS=$ROOT/models OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_NUM_PARALLEL=4 OLLAMA_NO_CLOUD=1 \
        ollama serve > $W/ollama.$1.log 2>&1 &
    server=$!; trap 'kill $server; wait $server 2>/dev/null' EXIT; ready
    for pass in $(seq ${PASSES:-2}); do for m in $MODELS; do
        if [ $1 = cpu ]; then bench cpu none $m $pass --cpu; else bench metal M4Max $m $pass; fi
    done; done;;
remote)
    address=$2 port=$3 label=$4 gpu=$5; : ${KEY:?}
    docker run --rm gvirtus-ollama cat /opt/gvirtus/etc/properties.json | \
        sed "s/127.0.0.1/$address/; s/9999/$port/; s/\"mode\": \"none\"/\"mode\": \"encrypt\"/; s|/etc/gvirtus/psk|/psk|" > $W/$label.json
    trap 'docker stop -t 3 gvirtus-ollama-bench > /dev/null 2>&1' EXIT
    for pass in $(seq ${PASSES:-2}); do for m in $MODELS; do for v in "" -gs; do
        sampling=; [ -z "$v" ] || sampling="-e LLAMA_ARG_BACKEND_SAMPLING=1"
        # Over the Internet the model takes minutes to arrive: more than the five that Ollama waits.
        # Docker removes the container of the run before some time after it stops: until then the name is taken.
        for _ in $(seq 60); do docker inspect gvirtus-ollama-bench > /dev/null 2>&1 || break; sleep 0.5; done
        # The key is read by root inside the container; the port is open only to the Mac itself.
        docker run -d --rm --name gvirtus-ollama-bench -p 127.0.0.1:$PORT:11434 -v $ROOT/models:/models:ro \
            -v $W/$label.json:/config.json:ro -v $KEY:/psk:ro -e OLLAMA_MODELS=/models -e GVIRTUS_CONFIG=/config.json \
            -e OLLAMA_NUM_PARALLEL=4 -e OLLAMA_LOAD_TIMEOUT=60m -e LLAMA_ARG_FIT_TARGET=${FIT_TARGET:-1024} $sampling gvirtus-ollama > /dev/null || exit 1
        ready
        bench $label$v $gpu $m $pass
        docker logs gvirtus-ollama-bench > $W/ollama.$label$v.log 2>&1; docker stop -t 3 gvirtus-ollama-bench > /dev/null
    done; done; done;;
*) sed -n '2,10s/^# \{0,1\}//p' $0;;
esac
