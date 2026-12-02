import json
import random
import re

import gradio as gr
import spaces
import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from peft.tuners.lora.layer import LoraLayer
from safetensors.torch import load_file

LORA_REPO = "axiomofmind/Moss-image-nsfw-uncensored-lora"
BASE_MODEL = "OpenMOSS-Team/MOSS-Image-SFT"
TRIGGER = "moss_xvstyle"
MAX_SEED = 2**31 - 1

# Obvious minor / age-ambiguous terms are refused. This is a coarse safety net, not a guarantee.
BLOCKED = re.compile(
    r"\b(child|children|kid|kids|minor|minors|underage|under-age|teen|teens|teenage|teenager|"
    r"schoolgirl|schoolboy|school\s*girl|school\s*boy|loli|lolita|shota|toddler|baby|infant|"
    r"preteen|pre-teen|juvenile|young\s*girl|little\s*girl|little\s*boy|\d{1,2}\s*(?:yo|y/o|years?\s*old)|"
    r"1[0-7]\s*-?\s*year)\b",
    re.IGNORECASE,
)


def load_pipeline():
    config_path = hf_hub_download(LORA_REPO, "adapter_config.json")
    weights_path = hf_hub_download(LORA_REPO, "pytorch_lora_weights.safetensors")
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    pipe = DiffusionPipeline.from_pretrained(
        BASE_MODEL,
        custom_pipeline="pipeline_moss_image",
        trust_remote_code=True,
        torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
    )
    pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)

    inject_adapter_in_model(
        LoraConfig(
            r=config["r"],
            lora_alpha=config["lora_alpha"],
            target_modules=config["target_modules"],
        ),
        pipe.transformer,
    )
    state = {
        k.removeprefix("transformer."): v
        for k, v in load_file(weights_path, device="cpu").items()
    }
    _, unexpected = set_peft_model_state_dict(pipe.transformer, state)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA tensors: {unexpected[:5]}")
    pipe.transformer.to(torch.bfloat16)
    return pipe


pipe = load_pipeline()
pipe.to("cuda")


def set_scale(scale: float):
    for layer in pipe.transformer.modules():
        if isinstance(layer, LoraLayer):
            layer.set_scale("default", scale)


@spaces.GPU(duration=120)
def generate(prompt, lora_scale, steps, width, height, seed, randomize_seed, is_adult):
    if not is_adult:
        raise gr.Error("You must confirm you are 18+ to use this demo.")
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please enter a prompt.")
    if BLOCKED.search(prompt):
        raise gr.Error("Prompt rejected: minors or age-ambiguous subjects are not allowed.")
    if not prompt.startswith(TRIGGER):
        prompt = f"{TRIGGER}, {prompt}"
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    set_scale(float(lora_scale))
    image = pipe(
        prompt,
        negative_prompt="",
        width=int(width),
        height=int(height),
        num_inference_steps=int(steps),
        guidance_scale=3.0,
        uncond_skip_layers=[22],
        generator=torch.Generator("cpu").manual_seed(int(seed)),
    ).images[0]
    return image, seed


EXAMPLES = [
    ["an adult woman with short curly black hair reclining on a green velvet sofa in soft morning window light, "
     "tasteful artistic nude, natural skin texture, three-quarter body portrait, photograph"],
    ["a realistic photograph of an adult woman in a burgundy lace camisole sitting on the edge of an unmade bed, "
     "warm bedside lamplight, medium full-body portrait"],
]

with gr.Blocks(title="Moss Image Adult LoRA (18+)") as demo:
    gr.Markdown(
        "# Moss Image NSFW LoRA demo (18+)\n"
        "Adult content. Only clearly adult, fictional subjects. No minors or age-ambiguous people, "
        "no non-consensual content, no real identifiable people. The trigger word `moss_xvstyle` is added automatically."
    )
    is_adult = gr.Checkbox(label="I am 18 or older and this content is lawful where I live", value=False)
    prompt = gr.Textbox(label="Prompt", lines=5, placeholder="Describe an adult scene in detail...")
    run = gr.Button("Generate", variant="primary")
    out = gr.Image(label="Result", format="png")
    with gr.Accordion("Advanced", open=False):
        lora_scale = gr.Slider(0.6, 1.0, value=0.8, step=0.05, label="LoRA scale (0.7-0.9 recommended)")
        steps = gr.Slider(10, 50, value=30, step=1, label="Inference steps")
        width = gr.Slider(512, 1536, value=1024, step=16, label="Width")
        height = gr.Slider(512, 1536, value=1024, step=16, label="Height")
        seed = gr.Slider(0, MAX_SEED, value=42, step=1, label="Seed")
        randomize_seed = gr.Checkbox(label="Randomize seed", value=True)
    gr.Examples(EXAMPLES, inputs=[prompt])
    run.click(
        generate,
        [prompt, lora_scale, steps, width, height, seed, randomize_seed, is_adult],
        [out, seed],
    )

demo.queue().launch()
