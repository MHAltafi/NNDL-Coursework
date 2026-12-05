import argparse

import torch

from src.config import device_name, load_config, resolve_path
from src.data import (combine_real_and_synthetic, fashion_dataset, generate_synthetic_dataset,
                      make_classifier_splits, make_gan_loader, make_loader, split_training_data)
from src.models import Generator, LeNet5, ProjectionDiscriminator
from src.training import train_classifier, train_gan
from src.utils import save_checkpoint, set_seed


def build_models(config):
    data = config["data"]
    gan = config["gan"]
    generator = Generator(gan["z_dim"], data["num_classes"], gan["generator_embedding_dim"], data["channels"])
    discriminator = ProjectionDiscriminator(data["num_classes"], gan["discriminator_embedding_dim"], data["channels"])
    return generator, discriminator


def main(config_path: str):
    config = load_config(config_path)
    set_seed(config["project"]["seed"])
    device = device_name(config)
    print(f"Using device: {device}")
    gan_set, classifier_set = split_training_data(config)
    gan_loader = make_gan_loader(gan_set, config)
    generator, discriminator = build_models(config)
    generator.to(device)
    discriminator.to(device)
    history, optimizer_g, optimizer_d = train_gan(generator, discriminator, gan_loader, config, device)
    save_checkpoint(resolve_path(config["gan"]["checkpoint"], config_path), {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_generator": optimizer_g.state_dict(),
        "optimizer_discriminator": optimizer_d.state_dict(),
        "history": history,
        "config": config,
    })
    train_set, test_set = make_classifier_splits(classifier_set, config)
    train_loader = make_loader(train_set, config, shuffle=True)
    test_loader = make_loader(test_set, config, shuffle=False)
    baseline = LeNet5(config["data"]["num_classes"]).to(device)
    baseline_history = train_classifier(baseline, train_loader, test_loader, config, device)
    save_checkpoint(resolve_path(config["classifier"]["baseline_checkpoint"], config_path), {
        "model": baseline.state_dict(),
        "history": baseline_history,
        "config": config,
    })
    synthetic = generate_synthetic_dataset(generator, config, device)
    augmented_loader = make_loader(combine_real_and_synthetic(train_set, synthetic), config, shuffle=True)
    augmented = LeNet5(config["data"]["num_classes"]).to(device)
    augmented_history = train_classifier(augmented, augmented_loader, test_loader, config, device)
    save_checkpoint(resolve_path(config["classifier"]["augmented_checkpoint"], config_path), {
        "model": augmented.state_dict(),
        "history": augmented_history,
        "config": config,
    })
    print("Saved GAN, baseline classifier, and augmented classifier checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Fashion-MNIST GAN pipeline.")
    parser.add_argument("--config", default="configs/config.yaml")
    main(parser.parse_args().config)
