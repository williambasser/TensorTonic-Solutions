import numpy as np
def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list[dict[str,list[int]]]:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    # Create an array of indices from 0 to N
    nums = np.arange(N)
    
    # Shuffle these indices if required
    if shuffle: 
        nums = np.random.default_rng(seed).permutation(nums)

    # Now we need to create the training and validation set, where the training set is 
    folds = []
    base = N // k
    extra = N % k
    start = 0
    for split in range(k):
        size = base + (1 if split < extra else 0)
        val_idx = nums[start:start + size]
        train_idx = np.concatenate([
            nums[:start], nums[start + size:]
        ])
        folds.append({"train_idx": train_idx, "val_idx": val_idx})
        start += size
    return folds