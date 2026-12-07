import pytest

torch = pytest.importorskip("torch")   # skipped automatically if PyTorch is not installed

from model import SimpleCNN


@pytest.mark.parametrize("channels, size", [(3, 32), (1, 28)])
def test_output_has_one_score_per_class(channels, size):
    model = SimpleCNN(channels, num_classes=10, image_size=size)
    scores = model(torch.randn(4, channels, size, size))
    assert scores.shape == (4, 10)


def test_has_three_conv_layers_each_followed_by_activation_and_pooling():
    model = SimpleCNN(3, 10, 32)
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    pools = [m for m in model.modules() if isinstance(m, torch.nn.MaxPool2d)]
    relus = [m for m in model.features.modules() if isinstance(m, torch.nn.ReLU)]
    assert len(convs) >= 3 and len(pools) == len(convs) and len(relus) == len(convs)


def test_model_can_learn_one_step():
    model = SimpleCNN(1, 10, 28, dropout=0.0)   # no dropout, so the loss is not random
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    images, labels = torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,))
    loss_fn = torch.nn.CrossEntropyLoss()
    before = loss_fn(model(images), labels).item()
    for _ in range(20):
        optimizer.zero_grad()
        loss_fn(model(images), labels).backward()
        optimizer.step()
    assert loss_fn(model(images), labels).item() < before
