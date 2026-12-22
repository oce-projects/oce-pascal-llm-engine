# Set up on two Tesla P40

There is no installer yet. These are the steps of the measured machine. You need Docker, an NVIDIA driver that still supports Pascal
(580 was used), 64 GB of free RAM and one folder, called `$DATA` here.

1. Clone this repository into `$DATA/repo`.
2. Build the image: `docker build -t oce-pascal:cuda12.6 $DATA/repo/docker`
3. Build the engine (6-10 minutes):
   `docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ARCH=sm_61 -v $DATA:/data -w /data/repo oce-pascal:cuda12.6 bash engine-q4e/build.sh`
4. Clone [Strata](https://github.com/Niko1221/Strata) at tag `v0.2.9` into `$DATA/strata-v0.2.9`. Inside the image, make its `.venv`
   and install its `requirements.txt`, then run `python3 /data/repo/engine-q35/serve_qwen4.py /data/strata-v0.2.9`.
5. Put the two GGUF shards in `$DATA/models`: a Q8_0 file of Qwen4-35B-A3B, or Unsloth's UD-Q6_K_XL.
6. Make the tokenizer folder with Strata's tool: `tools/strata_tokenizer.py --gguf FIRST_SHARD --out /data/prep`
7. `mkdir -p $DATA/log`, copy a file of `configs/` into `$DATA`, then `DATA=$DATA docker/run.sh p40-2x-q8.json`

The server speaks the OpenAI and Anthropic protocols on port 8080 of the container. It has no API key, and only the host can reach it.
The engine's own settings are described in [UPSTREAM_Q4E.md](UPSTREAM_Q4E.md); its links point to files of Scream-P100.
