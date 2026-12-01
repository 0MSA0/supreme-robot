import torch
from datasets.distributed import split_dataset_by_node
from torch.utils.data import IterableDataset, DataLoader


class StreamingSupremeDataset(IterableDataset):
    def __init__(self, hf_stream, tokenizer, max_length, stride):
        # hf_stream must already be shuffled and split per rank (see
        # create_streaming_dataloader). Splitting across DataLoader workers is
        # done by the Hugging Face stream itself when iterated inside a worker.
        self.hf_stream = hf_stream
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride

        self.eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    def set_epoch(self, epoch):
        # Different shuffle order per epoch (HF combines seed and epoch)
        self.hf_stream.set_epoch(epoch)

    def __iter__(self):
        token_buffer = []

        for item in self.hf_stream:

            tokens = self.tokenizer.encode(item["text"], allowed_special={"<|endoftext|>"})
            tokens.append(self.eos_id)
            token_buffer.extend(tokens)

            # Sobald der Buffer genug Tokens hat, Chunks ausgeben
            while len(token_buffer) >= self.max_length + 1:
                input_chunk = token_buffer[:self.max_length]
                target_chunk = token_buffer[1:self.max_length + 1]

                yield torch.tensor(input_chunk), torch.tensor(target_chunk)

                # Buffer um 'stride' weiterrücken
                token_buffer = token_buffer[self.stride:]


def create_streaming_dataloader(
    hf_stream,
    tokenizer,
    batch_size=4,
    max_length=256,
    stride=128,
    drop_last=True,
    num_workers=0,
    rank=0,
    world_size=1,
    seed=69420,
    buffer_size=10000,
):
    # The seed must be identical on every rank and worker: HF shuffles the
    # list of data files with it before handing files to ranks/workers, so
    # differing seeds could make two shards read the same file.
    stream = hf_stream.shuffle(seed=seed, buffer_size=buffer_size)

    # Give each DDP rank its own disjoint part of the data
    if world_size > 1:
        stream = split_dataset_by_node(stream, rank=rank, world_size=world_size)

    dataset = StreamingSupremeDataset(stream, tokenizer, max_length, stride)

    # IterableDataset: DataLoader must not be given shuffle=True (shuffling is
    # done by the HF stream above).
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
    )

    return dataloader
