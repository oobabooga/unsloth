# the AMD image has an old transformers: this set as the other jobs of today
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
M=$(mktemp -d); $I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors gguf; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0; export PYTHONPATH=$M/site:${PYTHONPATH:-}
