"""View construction over the DFS images of the available receivers (paper section "Subset View
Construction" and the view-construction rows of Table IV).

The DFS images of a sample are indexed receiver-major: with the available receivers sorted in ascending
order, the image of the p-th receiver (p = 0, 1, ...) and CSI ratio a (a = 0, 1, 2; ratio 1, 2, 3 in the
paper) has index 3 * p + a. A view is a tuple of image indices in ascending order; every view of one model
contains the same number of images. The order of the views is part of a trained model (it fixes which view
embedding goes to which position of the fusion Transformer) and must not be changed.
"""
import itertools
from typing import Dict, List, Sequence, Tuple

from .dfs import NUM_RATIOS

View = Tuple[int, ...]

VIEW_TYPES = ("image-pairs", "single-image", "per-receiver", "duplicated-single-image", "fused")

# Cap on the view count of image-pair views: V = min(C(3R, 2), MAX_VIEWS). With six receivers (153 pairs)
# the fixed subset PAIRS_36_OF_18 is used.
MAX_VIEWS = 36

# Number of copies of every single-image view in the duplicated-single-image control (Table IV):
# 4 x 9 single images = 36 views, the view count of the image-pair model on three receivers.
DUPLICATE_COPIES = 4


def receiver_images(receivers: Sequence[int]) -> List[int]:
    """Indices of the DFS images of the given 1-based receivers among the images of all receivers of a
    recording (receiver-major, in ascending receiver order)."""
    return [NUM_RATIOS * (r - 1) + a for r in sorted(receivers) for a in range(NUM_RATIOS)]


def parse_view_list(spec: str) -> List[View]:
    """Parse "a-b,c-d,..." into a list of views."""
    return [tuple(int(t) for t in v.split("-")) for v in spec.split(",") if v.strip()]


def format_view_list(views: Sequence[View]) -> str:
    """Inverse of :func:`parse_view_list`."""
    return ",".join("-".join(str(i) for i in v) for v in views)


# Fixed view lists of the paper. Image indices as in the module docstring.
#
# PAIRS_18_OF_9 and PAIRS_27_OF_9 (Table IV, three receivers, 9 images): nested subsets of the 36 image
# pairs (PAIRS_18_OF_9 < PAIRS_27_OF_9 < all pairs) in which every image lies in the same number of views
# (4 and 6). They were built by relabelling the 9 images with a permutation and taking difference classes
# {i, i + d mod 9}, d = 1..4 (9 pairs each, every image twice): two classes give 18 pairs, three give 27.
# Among 20000 permutations drawn with seed 3407, the first one whose numbers of within-receiver and
# same-ratio pairs came closest to their shares in the complete pair family (9 and 9 of 36) was used.
#
# PAIRS_9_OF_9 (Table IV): 9 of the pairs of PAIRS_18_OF_9 in which every image lies in two views, with
# 2 within-receiver pairs, 2 same-ratio pairs on two receivers and 5 pairs of different ratios.
#
# PAIRS_36_OF_18 (Tables II, V and VI, six receivers, 18 images): 36 of the 153 image pairs, chosen in the
# same way with difference classes {i, i + d mod 18}, d = 1..8, two classes; every image lies in four
# views and the numbers of within-receiver and same-ratio pairs are as close as possible to their shares
# in the complete family (18 and 45 of 153).
PAIRS_9_OF_9 = parse_view_list("0-4,0-5,1-2,1-7,2-3,3-6,4-8,5-7,6-8")
PAIRS_18_OF_9 = parse_view_list(
    "0-1,0-4,0-5,0-6,1-2,1-5,1-7,2-3,2-7,2-8,3-6,3-7,3-8,4-5,4-6,4-8,5-7,6-8")
PAIRS_27_OF_9 = parse_view_list(
    "0-1,0-2,0-3,0-4,0-5,0-6,1-2,1-5,1-6,1-7,1-8,2-3,2-4,2-7,2-8,3-5,3-6,3-7,3-8,4-5,4-6,4-7,4-8,"
    "5-7,5-8,6-7,6-8")
PAIRS_36_OF_18 = parse_view_list(
    "0-1,0-6,0-8,0-12,1-4,1-5,1-14,2-3,2-4,2-5,2-9,3-15,3-16,3-17,4-6,4-15,5-6,5-15,6-14,7-8,7-11,"
    "7-12,7-13,8-10,8-14,9-15,9-16,9-17,10-11,10-12,10-13,11-16,11-17,12-14,13-16,13-17")

# name -> (view list, number of DFS images it is defined on)
NAMED_VIEW_LISTS: Dict[str, Tuple[List[View], int]] = {
    "pairs9": (PAIRS_9_OF_9, 9),
    "pairs18": (PAIRS_18_OF_9, 9),
    "pairs27": (PAIRS_27_OF_9, 9),
    "pairs36-six-receivers": (PAIRS_36_OF_18, 18),
}


def build_views(view_type: str, num_receivers: int, ratios: Sequence[int] = (0, 1, 2)) -> List[View]:
    """Views of one of the view types compared in the paper.

    view_type:
        image-pairs              all pairs of the images of the given CSI ratios, capped at MAX_VIEWS
                                 views (six receivers: PAIRS_36_OF_18)
        single-image             one view per image
        per-receiver             one view per receiver with its three images
        duplicated-single-image  the single-image views, each DUPLICATE_COPIES times
        fused                    one view with all images
    ratios: 0-based CSI ratios whose images are used (image-pairs only).
    """
    n_images = NUM_RATIOS * num_receivers
    if view_type != "image-pairs" and tuple(ratios) != tuple(range(NUM_RATIOS)):
        raise ValueError("a subset of CSI ratios is only defined for image-pair views")
    if view_type == "image-pairs":
        images = [NUM_RATIOS * p + a for p in range(num_receivers) for a in sorted(set(ratios))]
        pairs = list(itertools.combinations(sorted(images), 2))
        if len(pairs) <= MAX_VIEWS:
            return pairs
        if len(images) == len(PAIRS_36_OF_18) // 2:      # all CSI ratios of six receivers
            return list(PAIRS_36_OF_18)
        raise ValueError(f"{len(pairs)} image pairs exceed the cap of {MAX_VIEWS} views and no fixed subset is "
                         "defined for this case; pass an explicit view list")
    if view_type == "single-image":
        return [(i,) for i in range(n_images)]
    if view_type == "per-receiver":
        return [tuple(range(NUM_RATIOS * p, NUM_RATIOS * (p + 1))) for p in range(num_receivers)]
    if view_type == "duplicated-single-image":
        return [(i,) for i in range(n_images)] * DUPLICATE_COPIES
    if view_type == "fused":
        return [tuple(range(n_images))]
    raise ValueError(f"unknown view type {view_type!r}, expected one of {VIEW_TYPES}")


def resolve_view_list(spec: str, num_images: int) -> List[View]:
    """A named list of NAMED_VIEW_LISTS or an explicit "a-b,c-d,..." list, checked against num_images."""
    if spec in NAMED_VIEW_LISTS:
        views, n = NAMED_VIEW_LISTS[spec]
        if n != num_images:
            raise ValueError(f"view list {spec!r} is defined on {n} DFS images, but there are {num_images}")
        return list(views)
    views = parse_view_list(spec)
    check_views(views, num_images)
    return views


def check_views(views: Sequence[View], num_images: int) -> None:
    """Every view: ascending distinct image indices < num_images; all views of the same size."""
    if not views:
        raise ValueError("empty view list")
    for v in views:
        if list(v) != sorted(set(v)) or v[0] < 0 or v[-1] >= num_images:
            raise ValueError(f"bad view {v}: needs ascending distinct image indices in [0, {num_images})")
    if len({len(v) for v in views}) != 1:
        raise ValueError("all views of one model must contain the same number of images")
