import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

class StreamingSupremeDataset(IterableDataset):
    def __init__(self, hf_stream, tokenizer, max_length, stride,
                 rank=0, world_size=1, seed=69420, buffer_size=10000):
        self.hf_stream = hf_stream
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.buffer_size = buffer_size

        self.eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    def __iter__(self):
        token_buffer = []

        worker_info = get_worker_info()
        if worker_info is None:
            shard = self.rank
        else:
            # Combine DDP rank and DataLoader worker into one shard index so
            # that every (rank, worker) pair consumes a distinct order.
            shard = self.rank * worker_info.num_workers + worker_info.id

        # Each shard gets its own shuffle order of the same stream. With
        # drop_last=True every rank still yields the same number of batches
        # per pass, keeping the DDP allreduces in step.
        stream = self.hf_stream.shuffle(
            seed=self.seed + shard * 7919, buffer_size=self.buffer_size
        )

        for item in stream:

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
    shuffle=True,
    drop_last=True,
    num_workers=0,
    rank=0,
    world_size=1,
    seed=69420,
    buffer_size=10000,
):

    # Create dataset (sharded per (rank, worker) pair)
    dataset = StreamingSupremeDataset(
        hf_stream,
        tokenizer,
        max_length,
        stride,
        rank=rank,
        world_size=world_size,
        seed=seed,
        buffer_size=buffer_size,
    )

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )

    return dataloader
