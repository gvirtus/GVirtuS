#!/bin/bash
# The GVirtuS server that lends a GPU to Ollama:
#
#     server.sh start NAME SUITE ADDRESS PORT MODE GPU     SUITE: tcp, ib; MODE: none, authenticate, encrypt
#     server.sh stop NAME
#
# ROOT holds the installation of GVirtuS (inst), Ollama (ollama) and the key (psk). The configuration written in
# ROOT/work/NAME.json is the one the client needs too. The server loads the CUDA libraries that come with Ollama,
# so that both sides run the same kernels.
ROOT=${ROOT:-$HOME/gvirtus-ollama}; G=$ROOT/inst; W=$ROOT/work; mkdir -p $W
action=$1 name=$2
if [ -f $W/$name.pid ]; then kill $(cat $W/$name.pid) 2>/dev/null; rm -f $W/$name.pid; sleep 1; fi
[ "$action" = start ] || exit 0
suite=$3 address=$4 port=$5 mode=$6 gpu=$7 protocol=tcp
if [ $suite = ib ]; then suite=infiniband-rdma protocol=ib; else suite=tcp/ip; fi
sed "s|\"tcp/ip\"|\"$suite\"|; s|\"protocol\": \"tcp\"|\"protocol\": \"$protocol\"|; s/127.0.0.1/$address/; s/9999/$port/
     s|\"mode\": \"none\"|\"mode\": \"$mode\"|; s|/etc/gvirtus/psk|$ROOT/psk|
     s|\"cuda_libraries\": \[\]|\"cuda_libraries\": [\"$ROOT/ollama/lib/ollama/cuda_v12\"]|
     /\"cu\(fft\|rand\|solver\|solverMg\|sparse\|dnn\)\"/d; /\"npp/d; /\"nvjpeg\"/d; s/\"nvml\",/\"nvml\"/" \
    $G/etc/properties.json > $W/$name.json
CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID GVIRTUS_HOME=$G LD_LIBRARY_PATH=$G/lib \
    nohup $G/bin/gvirtus-backend $W/$name.json > $W/$name.log 2>&1 < /dev/null &
echo $! > $W/$name.pid
