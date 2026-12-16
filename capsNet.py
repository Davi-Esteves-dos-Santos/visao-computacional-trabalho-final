import torch
import torch.nn.functional as F
from torch import nn

def softmax(input, dim=1):
    transposed_input = input.transpose(dim, len(input.size()) - 1)

    softmaxed_output = F.softmax(
        transposed_input.contiguous().view(-1, transposed_input.size(-1)),
        dim=-1
    )

    return softmaxed_output.view(*transposed_input.size()).transpose(
        dim,
        len(input.size()) - 1
    )


class CapsuleLayer(nn.Module):
    def __init__(
        self,
        num_capsules,
        num_route_nodes,
        in_channels,
        out_channels,
        kernel_size=None,
        stride=None,
        num_iterations=3
    ):
        super().__init__()

        self.num_route_nodes = num_route_nodes
        self.num_iterations = num_iterations
        self.num_capsules = num_capsules

        if num_route_nodes != -1:
            self.route_weights = nn.Parameter(
                torch.randn(
                    num_capsules,
                    num_route_nodes,
                    in_channels,
                    out_channels
                )
            )
        else:
            self.capsules = nn.ModuleList([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=0
                )
                for _ in range(num_capsules)
            ])

    def squash(self, tensor, dim=-1):
        squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
        scale = squared_norm / (1 + squared_norm)

        return scale * tensor / torch.sqrt(squared_norm + 1e-8)

    def forward(self, x):
        if self.num_route_nodes != -1:
            priors = (
                x.unsqueeze(0).unsqueeze(3)
                @ self.route_weights[:, None, :, :, :]
            )

            logits = torch.zeros_like(priors)

            for i in range(self.num_iterations):
                probs = softmax(logits, dim=2)

                outputs = self.squash(
                    (probs * priors).sum(dim=2, keepdim=True)
                )

                if i != self.num_iterations - 1:
                    delta_logits = (
                        priors * outputs
                    ).sum(dim=-1, keepdim=True)

                    logits = logits + delta_logits

        else:
            outputs = [
                capsule(x).view(x.size(0), -1, 1)
                for capsule in self.capsules
            ]

            outputs = torch.cat(outputs, dim=-1)
            outputs = self.squash(outputs)

        return outputs


class CapsuleNet(nn.Module):
    def __init__(
        self,
        num_classes,
        routing_iterations=3
    ):
        super().__init__()

        self.num_classes = num_classes
        self.routing_iterations = routing_iterations

        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=256,
            kernel_size=9,
            stride=1
        )

        self.primary_capsules = CapsuleLayer(
            num_capsules=8,
            num_route_nodes=-1,
            in_channels=256,
            out_channels=32,
            kernel_size=9,
            stride=2
        )

        self.digit_capsules = CapsuleLayer(
            num_capsules=num_classes,
            num_route_nodes=2048,
            in_channels=8,
            out_channels=16,
            num_iterations=routing_iterations
        )

        self.decoder = nn.Sequential(
            nn.Linear(16 * num_classes, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 3072),
            nn.Sigmoid()
        )

    def forward(self, x, y=None):
        x = F.relu(self.conv1(x), inplace=True)
        x = self.primary_capsules(x)

        x = self.digit_capsules(x).squeeze(2).squeeze(2).transpose(0, 1)

        classes = torch.linalg.vector_norm(x, dim=-1)

        
        classes = F.softmax(classes, dim=-1)

        if y is None:
            max_length_indices = classes.argmax(dim=1)

            y = F.one_hot(
                max_length_indices,
                num_classes=self.num_classes
            ).to(dtype=x.dtype, device=x.device)

        elif y.ndim == 1:
            y = F.one_hot(
                y,
                num_classes=self.num_classes
            ).to(dtype=x.dtype, device=x.device)

        reconstructions = self.decoder(
            (x * y[:, :, None]).reshape(x.size(0), -1)
        )

        return classes, reconstructions


class CapsuleLoss(nn.Module):
    def __init__(
        self,
        num_classes,
        reconstruction_weight=0.0005
    ):
        super().__init__()

        self.num_classes = num_classes
        self.reconstruction_weight = reconstruction_weight
        self.reconstruction_loss = nn.MSELoss(reduction="sum")

    def forward(self, images, labels, classes, reconstructions):
        if labels.ndim == 1:
            labels = F.one_hot(
                labels,
                num_classes=self.num_classes
            ).to(dtype=classes.dtype, device=classes.device)

        left = F.relu(0.9 - classes) ** 2
        right = F.relu(classes - 0.1) ** 2

        margin_loss = (
            labels * left
            + 0.5 * (1.0 - labels) * right
        ).sum()

        images = images.reshape(images.size(0), -1)

        reconstruction_loss = self.reconstruction_loss(
            reconstructions,
            images
        )

        return (
            margin_loss
            + self.reconstruction_weight * reconstruction_loss
        ) / images.size(0)