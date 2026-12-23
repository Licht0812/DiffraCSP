"""Sampling schedule and atom-count buckets."""


def sampling_settings(cfg):
    return cfg.sampling_method, cfg.sampling_steps * 2


def sampling_groups(lengths, cfg, candidates):
    total = len(lengths)
    order = sorted(range(total), key=lengths.__getitem__)
    raw_bins = getattr(cfg, "sampling_bins", None) or cfg.atom_count_bins
    bins = tuple((b + 3) // 4 * 4 for b in raw_bins)
    start, bucket_stop = 0, 0
    while start < total:
        if start == bucket_stop:
            cur = lengths[order[start]]
            atoms = next((b for b in bins if b >= cur), (cur + 7) // 8 * 8)
            while bucket_stop < total and lengths[order[bucket_stop]] <= atoms:
                bucket_stop += 1
            # Bound all-pair workspace while retaining complete trajectories.
            capacity = cfg.sampling_batch_size * min(128, atoms)**2 // atoms**2
            group_size = min(max(1, capacity // candidates), bucket_stop - start)
        stop = min(start + group_size, bucket_stop)
        rows = order[start:stop]
        yield start, stop, atoms, rows
        start = stop
