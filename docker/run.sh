#!/bin/bash
# Run Tridem in Docker.
#
#   docker/run.sh -m MODELS [--host ADDRESS] [--port PORT] [server options]
#
#   -m, --model   the folder with the model files, or one .gguf when the folder has several
#   --host        address to listen on (default 127.0.0.1 = this computer only); 0.0.0.0 = other computers too
#   --port        port to listen on (default 8080)
#   --api-key     key that clients must send; --api-key-file reads it from a file
#   --no-api-key  no key, also for other computers, and no warning about it
#   -h, --help    this text
#   Everything else goes to the server, for example --gpus 0 --parallel 2 (README.md: Options that matter).
#
#   Environment:  TRIDEM_API_KEY  the key, when no option names one
#                 MEMORY          RAM limit, for example 48g (default: all but 2 GiB)
#                 NAME, IMAGE     container and image name (default: tridem)
set -euo pipefail
usage() { sed -n '2,16s/^# \{0,1\}//p' "$0"; }
die() { echo "error: $*" >&2; exit 1; }

[ $# -gt 0 ] || { usage >&2; exit 1; }
case $1 in -*) ;; *) set -- -m "$@" ;; esac                  # docker/run.sh models = docker/run.sh -m models
path='' host=127.0.0.1 port=8080 key=${TRIDEM_API_KEY:-} given='' open='' served=mistral-5-nano rest=()
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --) rest+=("$@"); break ;;
    --model=*|--host=*|--port=*|--api-key=*|--api-key-file=*|--model-name=*) set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    -m|--model|--host|--port|--api-key|--api-key-file|--model-name)
      [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"
      case $1 in
        --host) host=$2 ;;
        --port) port=$2 ;;
        --api-key) key=$2 given=$1 ;;
        --api-key-file) [ -r "$2" ] || die "cannot read the key file: $2"; key=$(cat "$2") given=$1 ;;
        --model-name) served=$2; rest+=("$1" "$2") ;;
        *) path=$2 ;;
      esac
      shift 2 ;;
    --no-api-key) open=yes; shift ;;
    *) rest+=("$1"); shift ;;
  esac
done
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && [ "$port" -le 65535 ] || die "--port needs a number from 1 to 65535, not '$port'"
[ -n "$path" ] || die "no model given: add -m FOLDER"
[ -z "$open" ] || [ -z "$given" ] || die "$given and --no-api-key exclude each other"
[ -z "$open" ] || key=''
if [[ ! $key =~ [^[:space:]] ]]; then
  [ -z "$given" ] || die "the key of $given is empty"
  key=''
fi

# the files: a folder, or one model file with the drafter and the picture file beside it or one folder up
model=''
if [ -d "$path" ]; then
  models=$(readlink -f "$path")
elif [ -f "$path" ]; then
  file=$(readlink -f "$path"); models=$(dirname "$file"); up=$(dirname "$models")
  if ! compgen -G "$models/mtp-*.gguf" >/dev/null && compgen -G "$up/mtp-*.gguf" >/dev/null; then models=$up; fi
  model=${file#"$models"/}
else
  die "no such file or folder: $path"
fi
find_one() { (cd "$models" && find . -name "$1" -type f | sort | head -1 | cut -c3-); }
mtp=$(find_one 'mtp-*Q8_0.gguf'); mmproj=$(find_one 'mmproj*.gguf')
if [ -z "$model" ]; then                                     # the only GGUF that is neither of these two (first part of a split file)
  mapfile -t found < <(cd "$models" && find . -name '*.gguf' -type f ! -name 'mtp-*' ! -name 'mmproj*' | grep -vE -- '-0000[2-9]-of-|-000[1-9][0-9]-of-' | sort | cut -c3-)
  [ ${#found[@]} -gt 0 ] || die "no model file (.gguf) in $path"
  [ ${#found[@]} -eq 1 ] || die "several models in $path, choose one:$(printf '\n  -m %q' "${found[@]/#/${path%/}/}")"
  model=${found[0]}
fi
args=(-m "/models/$model")
if [ -n "$mtp" ]; then args+=(--mtp "/models/$mtp"); else echo "warning: no drafter (mtp-*Q8_0.gguf) in $path: answers will be much slower" >&2; fi
if [ -n "$mmproj" ]; then args+=(--mmproj "/models/$mmproj"); else echo "note: no picture file (mmproj*.gguf) in $path: pictures are off" >&2; fi

case $host in 127.*|localhost|::1) alone=yes ;; *) alone='' ;; esac       # alone = only this computer can reach it
[ -n "$key" ] || [ -z "$alone$open" ] || args+=(--no-api-key)
case $host in localhost) listen=127.0.0.1 ;; *:*) listen="[$host]" ;; *) listen=$host ;; esac
name=${NAME:-tridem}
again="docker rm $name    then run this again (the lifetime token counts stay)"
case $(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || true) in
  '') ;;
  running|restarting|paused) die "Tridem is running already (container \"$name\"). To stop it: docker stop $name
  For other options:   docker stop $name, then $again" ;;
  exited) die "there is a stopped container \"$name\".
  Same options again:  docker start $name
  Other options:       $again" ;;
  *) die "there is a container \"$name\" that never started. Remove it: $again" ;;
esac
# Memory: all but 2 GiB of this computer's, because the model is locked in RAM and would freeze a computer it does not fit.
memory=${MEMORY:-$(awk '/^MemTotal/ {print int($2 / 1024) - 2048}' /proc/meminfo)m}
# Tridem never connects to anything; everything is read-only except a temporary folder for pictures and the volume with the lifetime token counts
# the key travels in the environment, not on Docker's command line
if ! refused=$(TRIDEM_API_KEY=$key docker run -d --name "$name" --gpus all --restart on-failure:3 --stop-timeout 60 -p "$listen:$port:8080" \
  --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,size=2g,mode=1777 --ulimit memlock=-1:-1 --memory "$memory" --memory-swap "$memory" \
  -e TRIDEM_API_KEY -v "$name-data:/data" -v "$models:/models:ro" "${IMAGE:-tridem}" --host 0.0.0.0 "${args[@]}" "${rest[@]}" 2>&1 >/dev/null); then
  docker rm "$name" >/dev/null 2>&1 || true                  # what never started must not be in the way of the next try (the volume stays)
  case $refused in
    *"already in use"*|*"already allocated"*) why="another program uses port $port. Choose another one: --port 8081" ;;
    *"select device driver"*) why="containers cannot see the cards. Install the NVIDIA container toolkit and restart Docker (README.md: What you need)" ;;
    *"Unable to find image"*) why="there is no Tridem image yet. Download it:
  docker pull ghcr.io/saikiran-rs/tridem && docker tag ghcr.io/saikiran-rs/tridem ${IMAGE:-tridem}" ;;
    *"permission denied"*) why="you may not use Docker yet: sudo usermod -aG docker \$USER, then log out and in again" ;;
    *"command not found"*) why="Docker is not installed (README.md: What you need)" ;;
    *) why="Docker could not start Tridem" ;;
  esac
  die "$why
  Docker says: $(grep -v -e '^$' -e '--help' <<<"$refused" | tail -1)"
fi

for _ in 1 2 3 4 5 6 7 8; do                                 # a wrong option shows within seconds: say so here, not only in the log
  sleep 0.5
  if [ "$(docker inspect -f '{{.State.Status}} {{.RestartCount}}' "$name")" != "running 0" ]; then
    echo "error: Tridem did not start. The end of its log (docker logs $name):" >&2
    docker logs --tail 5 "$name" >&2
    exit 1
  fi
done
# this computer's address in its network: the one it would use towards the outside (192.0.2.1 is reserved for examples; nothing is sent)
network_address() { { ip -4 route get 192.0.2.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p' || true; hostname -I | tr ' ' '\n' | grep -F .; } 2>/dev/null | head -1 || true; }
others=''
case $listen in
  0.0.0.0) others=$(network_address); others=${others:-ADDRESS-OF-THIS-COMPUTER}; listen=127.0.0.1 ;;
  '[::]') listen='[::1]' ;;
esac
needs="no key needed"; [ -z "$key" ] || needs="with your API key"
cat <<END
Tridem is loading the model; this takes 1 to 4 minutes. Then:
  Chat page:             http://$listen:$port
  For apps and agents:   http://$listen:$port/v1  (OpenAI API, model $served, $needs)
${others:+  From other computers:  http://$others:$port and http://$others:$port/v1
}  Progress and errors:   docker logs -f $name
  Stop, start again:     docker stop $name, docker start $name
END
[ -n "$key$alone$open" ] || echo "warning: no API key: everyone in your network can use the model.
  Set one with --api-key KEY, or add --no-api-key to hide this warning." >&2
