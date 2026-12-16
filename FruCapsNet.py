import torch.nn as nn
import torch
from SCBAM import SCBAM
import torch.nn.functional as F

class FruCapsNet(nn.Module):
    def __init__(
        self,
        num_classes,
        input_channels=3,
        input_size=128,
        routing_iterations=3,
        routing_chunk_size=512
    ):
        super().__init__()

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.input_size = input_size
        self.routing_iterations = routing_iterations
        self.routing_chunk_size = routing_chunk_size

        self.conv1 = nn.Conv2d(
            input_channels, 16, kernel_size=5, stride=1, padding=2
        )

        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=5, stride=1, padding=2
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.scbam = SCBAM(
            channels=32,
            groups=8
        )

        self.primary_capsules = nn.Conv2d(
            32, 16 * 8, kernel_size=3, stride=1, padding=1
        )

        self.class_capsule_weights = nn.Parameter(
            torch.empty(num_classes, 8, 16)
        )

        nn.init.xavier_uniform_(self.class_capsule_weights)

        self.decoder = nn.Sequential(
            nn.Linear(num_classes * 16, 512),
            nn.ReLU(inplace=True),

            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),

            nn.Linear(
                1024,
                input_channels * input_size * input_size
            ),
            nn.Sigmoid()
        )

    def squash(self, x, dim=-1):
        squared_norm = torch.sum(x ** 2, dim=dim, keepdim=True)

        scale = squared_norm / (1.0 + squared_norm)

        return scale * x / torch.sqrt(squared_norm + 1e-8)

    def dynamic_routing(self, capsules):
        batch_size, num_primary, capsule_dim = capsules.shape

        routing_logits = capsules.new_zeros(
            batch_size, num_primary, self.num_classes
        )

        class_capsules = None

        for iteration in range(self.routing_iterations):
            output_sum = capsules.new_zeros(
                batch_size, self.num_classes, 16
            )

            for start in range(0, num_primary, self.routing_chunk_size):
                end = min(
                    start + self.routing_chunk_size,
                    num_primary
                )

                capsule_chunk = capsules[:, start:end]

                predictions = torch.einsum(
                    "bni,cio->bcno",
                    capsule_chunk,
                    self.class_capsule_weights
                )

                coupling = F.softmax(
                    routing_logits[:, start:end],
                    dim=-1
                ).transpose(1, 2).unsqueeze(-1)

                output_sum = output_sum + (
                    coupling * predictions
                ).sum(dim=2)

            class_capsules = self.squash(output_sum)

            if iteration < self.routing_iterations - 1:
                agreement_chunks = []

                for start in range(
                    0, num_primary, self.routing_chunk_size
                ):
                    end = min(
                        start + self.routing_chunk_size,
                        num_primary
                    )

                    capsule_chunk = capsules[:, start:end]

                    predictions = torch.einsum(
                        "bni,cio->bcno",
                        capsule_chunk,
                        self.class_capsule_weights
                    )

                    agreement = (
                        predictions * class_capsules.unsqueeze(2)
                    ).sum(dim=-1)

                    agreement_chunks.append(
                        agreement.transpose(1, 2)
                    )

                routing_logits = routing_logits + torch.cat(
                    agreement_chunks, dim=1
                )

        return class_capsules

    def forward(self, x, y=None):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = self.scbam(x)

        x = self.primary_capsules(x)

        batch_size, _, height, width = x.shape

        x = x.reshape(batch_size, 16, 8, height, width)
        x = x.permute(0, 3, 4, 1, 2).contiguous()
        x = x.reshape(batch_size, -1, 8)

        x = self.squash(x)

        class_capsules = self.dynamic_routing(x)

        classes = torch.linalg.vector_norm(
            class_capsules, dim=-1
        )

        if y is None:
            y = classes.argmax(dim=1)

        if y.ndim == 1:
            y = F.one_hot(
                y.long(),
                num_classes=self.num_classes
            ).to(
                dtype=class_capsules.dtype,
                device=class_capsules.device
            )

        masked_capsules = class_capsules * y[:, :, None]

        reconstructions = self.decoder(
            masked_capsules.reshape(batch_size, -1)
        )

        reconstructions = reconstructions.reshape(
            batch_size,
            self.input_channels,
            self.input_size,
            self.input_size
        )

        return classes, reconstructions


class FruCapsNetLoss(nn.Module):
    def __init__(
        self,
        num_classes,
        reconstruction_weight=0.0005,
        positive_margin=0.9,
        negative_margin=0.1,
        negative_weight=0.5
    ):
        super().__init__()

        self.num_classes = num_classes
        self.reconstruction_weight = reconstruction_weight
        self.positive_margin = positive_margin
        self.negative_margin = negative_margin
        self.negative_weight = negative_weight

    def forward(self, images, labels, classes, reconstructions):
        labels = F.one_hot(
            labels.long(),
            num_classes=self.num_classes
        ).to(
            dtype=classes.dtype,
            device=classes.device
        )

        positive_loss = labels * F.relu(
            self.positive_margin - classes
        )

        negative_loss = self.negative_weight * (1.0 - labels) * F.relu(
            classes - self.negative_margin
        )

        margin_loss = (
            positive_loss + negative_loss
        ).sum(dim=1).mean()

        reconstruction_loss = (
            (reconstructions - images)
            .pow(2)
            .flatten(start_dim=1)
            .sum(dim=1)
            .mean()
        )

        return (
            margin_loss
            + self.reconstruction_weight * reconstruction_loss
        )