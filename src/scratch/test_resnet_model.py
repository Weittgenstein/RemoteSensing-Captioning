import torch
import torch.nn.functional as F

from src.scratch.baseline_model import (
    ScratchBaseline,
    PAD_ID,
    BOS_ID,
    EOS_ID,
)
from src.scratch.resnet_model import ScratchResNet18, build_model


VOCAB_SIZE = 1891
D_MODEL = 256
MAX_LEN = 40
BATCH = 2
SEQ_LEN = 12


def make_inputs(seed=0):
    generator = torch.Generator().manual_seed(seed)

    images = torch.rand(BATCH, 3, 224, 224, generator=generator)

    tokens = torch.randint(
        4, VOCAB_SIZE, (BATCH, SEQ_LEN), generator=generator
    )
    tokens[:, 0] = BOS_ID

    return images, tokens


def count(module):
    return sum(p.numel() for p in module.parameters())


def check_shapes(model):
    images, tokens = make_inputs()

    with torch.no_grad():
        features = model.encoder(images)
        memory = model.encode_images(images)
        logits = model(images, tokens)

    assert features.shape == (BATCH, 512, 7, 7), features.shape
    assert memory.shape == (BATCH, 49, D_MODEL), memory.shape
    assert logits.shape == (BATCH, SEQ_LEN, VOCAB_SIZE), logits.shape

    print("1. Shapes")
    print(f"   ResNet18 feature map: {tuple(features.shape)}")
    print(f"   Visual tokens:        {tuple(memory.shape)}")
    print(f"   Decoder logits:       {tuple(logits.shape)}")


def check_parameters(model):
    v1 = ScratchBaseline(VOCAB_SIZE, D_MODEL, MAX_LEN)

    encoder = (
        count(model.encoder)
        + count(model.visual_proj)
        + model.visual_pos.numel()
    )
    v1_encoder = count(v1.encoder) + v1.visual_pos.numel()

    total, v1_total = count(model), count(v1)
    decoder_side = total - encoder

    # The decoder side must be identical to v1.
    assert decoder_side == v1_total - v1_encoder

    print("2. Parameters")
    print(f"   v2 total:   {total:,}   (v1: {v1_total:,})")
    print(
        f"   v2 encoder: {encoder:,} = {encoder / total:.2%} of the model"
        f"   (v1: {v1_encoder:,} = {v1_encoder / v1_total:.2%})"
    )
    print(f"   Decoder side unchanged from v1: {decoder_side:,}")


def check_gradient_flow(model):
    model.train()
    model.zero_grad(set_to_none=True)

    images, tokens = make_inputs()
    logits = model(images, tokens[:, :-1])

    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        tokens[:, 1:].reshape(-1),
        ignore_index=PAD_ID,
    )
    loss.backward()

    missing, not_finite, zero = [], [], []

    for name, param in model.named_parameters():
        if param.grad is None:
            missing.append(name)
        elif not torch.isfinite(param.grad).all():
            not_finite.append(name)
        elif param.grad.abs().sum() == 0:
            zero.append(name)

    assert not missing, f"No gradient: {missing}"
    assert not not_finite, f"Non-finite gradient: {not_finite}"
    assert not zero, f"Zero gradient: {zero}"

    def grad_norm(module):
        return torch.sqrt(sum(
            p.grad.pow(2).sum() for p in module.parameters()
        )).item()

    print("3. Gradient flow")
    print(f"   Loss: {loss.item():.4f}")
    print(f"   All {sum(1 for _ in model.parameters())} parameter "
          "tensors receive finite, non-zero gradients")
    for label, module in [
        ("ResNet18 conv1 (first layer)", model.encoder[0]),
        ("ResNet18 layer4 (last block)", model.encoder[7]),
        ("Visual projection", model.visual_proj),
        ("Transformer decoder", model.decoder),
        ("Output projection", model.output),
    ]:
        print(f"   Grad norm, {label:<29} {grad_norm(module):.4e}")

    model.zero_grad(set_to_none=True)


def check_causal_mask(model):
    model.eval()
    images, tokens = make_inputs()

    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % VOCAB_SIZE

    with torch.no_grad():
        a = model(images, tokens)
        b = model(images, changed)

    # Every position before the changed token must be identical.
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)

    print("4. Causal mask: earlier positions do not see later tokens")


def check_image_dependence(model):
    model.eval()
    images, tokens = make_inputs(seed=0)
    other_images, _ = make_inputs(seed=1)

    with torch.no_grad():
        a = model(images, tokens)
        b = model(other_images, tokens)

    difference = (a - b).abs().mean().item()
    assert difference > 1e-4

    print(
        "5. Image dependence: different images change the logits "
        f"(mean difference {difference:.4f})"
    )


def check_generation(model):
    model.eval()
    images, _ = make_inputs()

    generated = model.generate(images)

    assert len(generated) == BATCH
    for sequence in generated:
        assert 1 <= len(sequence) <= MAX_LEN - 1
        assert all(0 <= t < VOCAB_SIZE for t in sequence)
        assert BOS_ID not in sequence

    print(
        "6. Greedy generation: "
        f"{BATCH} sequences, lengths {[len(s) for s in generated]}, "
        f"EOS reached: {[EOS_ID in s for s in generated]}"
    )


def check_round_trip(model):
    model.eval()

    config = {
        "architecture": "v2_resnet18",
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "max_len": MAX_LEN,
    }

    rebuilt = build_model(config)
    rebuilt.load_state_dict(model.state_dict())
    rebuilt.eval()

    images, tokens = make_inputs()

    with torch.no_grad():
        assert torch.allclose(
            model(images, tokens), rebuilt(images, tokens), atol=1e-6
        )

    # Old v1 checkpoints have no "architecture" key.
    v1_config = {k: v for k, v in config.items() if k != "architecture"}
    assert isinstance(build_model(v1_config), ScratchBaseline)
    assert not isinstance(build_model(v1_config), ScratchResNet18)

    print("7. Checkpoint round trip: build_model() restores identical outputs")


def check_bf16():
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        print("8. BF16: skipped, no BF16-capable GPU available")
        return

    device = torch.device("cuda")
    model = ScratchResNet18(VOCAB_SIZE, D_MODEL, MAX_LEN).to(device)
    model.train()

    images, tokens = make_inputs()
    images, tokens = images.to(device), tokens.to(device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(images, tokens[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            tokens[:, 1:].reshape(-1),
        )

    loss.backward()
    assert torch.isfinite(loss)

    memory_mb = torch.cuda.max_memory_allocated() / 2**20

    print(
        f"8. BF16 on {torch.cuda.get_device_name(0)}: loss "
        f"{loss.item():.4f}, peak memory {memory_mb:.0f} MB "
        f"for batch {BATCH}"
    )


def main():
    torch.manual_seed(42)

    model = ScratchResNet18(VOCAB_SIZE, D_MODEL, MAX_LEN)

    print("=== v2 ResNet18 Model Checks ===\n")

    check_shapes(model)
    check_parameters(model)
    check_gradient_flow(model)
    check_causal_mask(model)
    check_image_dependence(model)
    check_generation(model)
    check_round_trip(model)
    check_bf16()

    print("\nAll basic checks passed!")


if __name__ == "__main__":
    main()
