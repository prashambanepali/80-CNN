import random
from pathlib import Path
from typing import List, Tuple
from collections import defaultdict
import random
import tensorflow as tf
from .config import CLASS_NAMES, IMG_SIZE, SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO

def list_feature_pairs(ela_root: Path, srm_root: Path) -> List[Tuple[str, str, int]]:
    items = []
    for li, cname in enumerate(CLASS_NAMES):
        ela_dir = ela_root / cname
        srm_dir = srm_root / cname
        if not ela_dir.exists():
            raise FileNotFoundError(f"Missing ELA folder: {ela_dir}")
        if not srm_dir.exists():
            raise FileNotFoundError(f"Missing SRM folder: {srm_dir}")

        for p in sorted(ela_dir.glob("*")):
            if p.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".webp"]:
                continue
            srm_p = srm_dir / p.name
            if not srm_p.exists():
                raise FileNotFoundError(f"Missing SRM feature for {p.name} in {srm_dir}")
            items.append((str(p), str(srm_p), li))
    return items


def split_items(items, seed=SEED):
    by_class = defaultdict(list)
    for ela_p, srm_p, y in items:
        by_class[int(y)].append((ela_p, srm_p, y))

    rng = random.Random(seed)
    train, val, test = [], [], []

    for y, lst in by_class.items():
        rng.shuffle(lst)
        n = len(lst)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)
        train.extend(lst[:n_train])
        val.extend(lst[n_train:n_train + n_val])
        test.extend(lst[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test

def _decode_image(path: tf.Tensor, channels: int) -> tf.Tensor:
    b = tf.io.read_file(path)
    img = tf.image.decode_image(b, channels=channels, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="bilinear")
    return img

def _pair_augment_stateless(ela: tf.Tensor, srm: tf.Tensor, seed: tf.Tensor):
    # same flips for both
    ela = tf.image.stateless_random_flip_left_right(ela, seed=seed)
    srm = tf.image.stateless_random_flip_left_right(srm, seed=seed)

    seed2 = seed + tf.constant([1, 7], dtype=tf.int32)
    ela = tf.image.stateless_random_flip_up_down(ela, seed=seed2)
    srm = tf.image.stateless_random_flip_up_down(srm, seed=seed2)

    # brightness/contrast only for ELA (keep SRM stable)
    seed3 = seed + tf.constant([3, 11], dtype=tf.int32)
    ela = tf.image.stateless_random_brightness(ela, max_delta=0.10, seed=seed3)
    seed4 = seed + tf.constant([5, 13], dtype=tf.int32)
    ela = tf.image.stateless_random_contrast(ela, lower=0.90, upper=1.10, seed=seed4)

    # same crop/zoom for both
    seed5 = seed + tf.constant([9, 21], dtype=tf.int32)
    crop_size = tf.random.stateless_uniform([], seed=seed5, minval=210, maxval=IMG_SIZE+1, dtype=tf.int32)

    ela = tf.image.stateless_random_crop(ela, size=[crop_size, crop_size, 3], seed=seed5)
    srm = tf.image.stateless_random_crop(srm, size=[crop_size, crop_size, 1], seed=seed5)

    ela = tf.image.resize(ela, (IMG_SIZE, IMG_SIZE))
    srm = tf.image.resize(srm, (IMG_SIZE, IMG_SIZE))
    return ela, srm

def make_tf_dataset(items: List[Tuple[str, str, int]], batch_size: int, training: bool):
    ela_paths = [x[0] for x in items]
    srm_paths = [x[1] for x in items]
    labels    = [x[2] for x in items]

    ds = tf.data.Dataset.from_tensor_slices((ela_paths, srm_paths, labels))

    if training:
        ds = ds.shuffle(buffer_size=min(len(items), 20000), seed=SEED, reshuffle_each_iteration=True)

    def _load(ela_p, srm_p, y):
        ela = _decode_image(ela_p, channels=3)
        srm = _decode_image(srm_p, channels=1)

        y = tf.one_hot(y, depth=len(CLASS_NAMES))

        if training:
            h = tf.strings.to_hash_bucket_fast(ela_p, 2**31-1)
            seed = tf.stack([tf.cast(h, tf.int32), tf.cast(h // 7, tf.int32)])
            ela2, srm2 = _pair_augment_stateless(ela, srm, seed)
            return (ela2, srm2), y

        return (ela, srm), y

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
