import hashlib, re, random, os, json, shutil, math, subprocess, ast, operator
import comfy  # type: ignore
import torch  # type:ignore
import folder_paths as comfy_paths  # type: ignore

_lora_cache = {}


# Arithmetic-only expression evaluator built on the ast module (no dynamic
# code execution — the registry bans that as an RCE risk, and a sandbox around
# it is bypassable anyway). ast walks the parse tree and runs only whitelisted
# operators + math functions, so an untrusted expression can't reach arbitrary
# code.
_MATH_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_MATH_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCS = {n: getattr(math, n) for n in dir(math) if not n.startswith("__")}
# The four builtins graphs keep reaching for; `math` has none of these names, so nothing is shadowed.
_MATH_FUNCS.update(abs=abs, min=min, max=max, round=round)


class RefusedExpression(ValueError):
    """safe_math refused the expression itself (its syntax, a name, a call) - always an authoring
    bug, unlike an arithmetic error (division by zero, a math domain error) on some inputs."""


def safe_math(expression, variables):
    """Evaluate an arithmetic `expression` string with the given `variables`
    dict, using only +-*///%** , comparisons, math.* functions, abs/min/max/round
    and numeric literals. Raises RefusedExpression (a ValueError) on anything else
    (attribute access, calls to other names, imports, etc.)."""
    _CMP = {
        ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    }

    def _ev(node):
        if isinstance(node, ast.Constant):  # numbers (and bools)
            return node.value
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            raise RefusedExpression(f"unknown name '{node.id}'")
        if isinstance(node, ast.BinOp) and type(node.op) in _MATH_BINOPS:
            return _MATH_BINOPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _MATH_UNARYOPS:
            return _MATH_UNARYOPS[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return _CMP[type(node.ops[0])](_ev(node.left), _ev(node.comparators[0]))
        if isinstance(node, ast.IfExp):  # `body if test else orelse`
            return _ev(node.body) if _ev(node.test) else _ev(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _MATH_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise RefusedExpression(f"disallowed call '{getattr(node.func, 'id', '?')}'")
            return fn(*[_ev(a) for a in node.args])
        raise RefusedExpression(f"disallowed expression: {ast.dump(node)}")

    # Parse in the default module mode and pull out the single expression, so
    # the source carries no dynamic-execution keyword at all.
    try:
        parsed = ast.parse(expression).body
    except SyntaxError as e:
        raise RefusedExpression(f"not a valid expression ({e.msg})") from e
    if len(parsed) != 1 or not isinstance(parsed[0], ast.Expr):
        raise RefusedExpression("expected a single arithmetic expression")
    return _ev(parsed[0].value)


def is_empty_value(value):
    """True if value is 'empty' for any ComfyUI type.

    Empty: None, empty string/list/tuple/dict, zero-element tensor
    (IMAGE/MASK/LATENT with 0 batch), AUDIO with an empty waveform.
    Not empty: 0, 0.0, False, and any populated value.
    """
    # ponytail: falsiness would wrongly treat 0/0.0/False as empty.
    if value is None:
        return True
    # tensors: empty = zero elements. 0-d scalar tensors have numel 1 (len() would crash).
    if torch.is_tensor(value):
        return value.numel() == 0
    # AUDIO is {"waveform": tensor, "sample_rate": int}; empty = empty waveform.
    if isinstance(value, dict):
        wf = value.get("waveform")
        if torch.is_tensor(wf):
            return wf.numel() == 0
        return len(value) == 0
    if hasattr(value, "__len__"):
        return len(value) == 0
    return False


def values_equal(a, b):
    """Equality that survives tensors nested anywhere inside the value.

    Plain `a == b` blows up on an IMAGE/LATENT ("Boolean value of Tensor with
    more than one element is ambiguous") and on any list or dict holding one,
    so recurse into containers and use torch.equal on the tensors themselves.
    """
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return False
        # device guard: torch.equal raises across cpu/cuda instead of returning False
        return a.shape == b.shape and a.device == b.device and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:
        # ponytail: exotic objects (LazyAudioMap, model wrappers) that neither
        # compare nor convert to bool — identity is the only honest answer.
        return a is b


def round_to_multiple(value, multiple_of, round):
    if multiple_of <= 0:
        return (value,)  # avoid division by zero

    if round:
        rounded = math.ceil(value / multiple_of) * multiple_of
    else:
        rounded = math.floor(value / multiple_of) * multiple_of

    return rounded


def crop_offset(outer, inner, position, axis):
    """Top-left offset to place an `inner`-sized crop inside `outer` along one
    axis, given a position anchor. axis 'x' honors left/right, axis 'y' honors
    top/bottom; center (and the irrelevant axis) centers."""
    if position == "left" and axis == "x":
        return 0
    if position == "right" and axis == "x":
        return outer - inner
    if position == "top" and axis == "y":
        return 0
    if position == "bottom" and axis == "y":
        return outer - inner
    return (outer - inner) // 2


def create_mask_from_bbox(
    image_tensor, bbox, normalized=False, bbox_format="xywh"
):
    if len(image_tensor.shape) == 4:
        B, H, W, _ = image_tensor.shape
    else:
        B, H, W = image_tensor.shape

    device = image_tensor.device
    dtype = (
        image_tensor.dtype
        if image_tensor.dtype in [torch.float32, torch.float16]
        else torch.float32
    )

    if bbox_format == "xywh":
        x_min, y_min, box_w, box_h = bbox
        if normalized:
            x_min *= W
            y_min *= H
            box_w *= W
            box_h *= H
        x_max = x_min + box_w
        y_max = y_min + box_h
    elif bbox_format == "xyxy":
        x_min, y_min, x_max, y_max = bbox
        if normalized:
            x_min *= W
            y_min *= H
            x_max *= W
            y_max *= H
    else:
        raise ValueError(f"Unsupported bbox_format: {bbox_format}")

    x_min = int(max(0, min(x_min, W)))
    y_min = int(max(0, min(y_min, H)))
    x_max = int(max(x_min, min(x_max, W)))
    y_max = int(max(y_min, min(y_max, H)))

    mask = torch.zeros((B, H, W), dtype=dtype, device=device)
    mask[:, y_min:y_max, x_min:x_max] = 1.0

    return mask  # shape: [B, H, W]


class AlwaysEqualProxy(str):
    def __eq__(self, _):
        return True

    def __ne__(self, _):
        return False


def copy_folder(src: str, dst: str):
    """
    Recursively copies all contents from src folder to dst folder.
    Creates dst if it doesn't exist.
    """
    if not os.path.exists(dst):
        os.makedirs(dst)

    for item in os.listdir(src):
        s = os.path.join(src, item)
        d = os.path.join(dst, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


def write_lines_to_file(path: str, lines: list[str]) -> None:
    """
    Overwrites the file at `path` with each string from `lines` on its own line.
    """
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def build_path(folder, filename):
    """Join folder and filename and return full path."""
    return os.path.join(folder, filename)


def read_lines(file_path):
    """Read a text file and return a list of cleaned lines."""
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def list_text_files(folder_path):
    """Return a list of .txt filenames in the given folder."""
    return [
        filename
        for filename in os.listdir(folder_path)
        if filename.endswith(".txt")
        and os.path.isfile(os.path.join(folder_path, filename))
    ]


def load_json_dict_abs(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[MpiNodes] Error loading JSON from {path}: {e}")
        return {}


def save_json_dict_abs(data, path):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"[MpiNodes] Error saving JSON to {path}: {e}")


def load_json_dict(filename):
    """
    data = load_json_dict("user/presets.json")
    print(data.get("preset_1", {}))
    """
    path = os.path.join(os.path.dirname(__file__), filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[MpiNodes] Error loading {filename}: {e}")
        return {}


def save_json_dict(data, filename):
    """
    my_data = {
        "preset_1": {
            "choices": ["apple", "banana", "cherry"]
        }
    }

    save_json_dict(my_data, "user/presets.json")
    """
    path = os.path.join(os.path.dirname(__file__), filename)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"[MpiNodes] Error saving {filename}: {e}")


def aspect_ratio(width, height):
    ratio = width / height
    standard_ratios = {
        "1:1": 1.0,
        "4:3": 4 / 3,
        "3:2": 3 / 2,
        "16:9": 16 / 9,
        "9:16": 9 / 16,
        "2:3": 2 / 3,
        "3:4": 3 / 4,
    }
    closest = min(standard_ratios.items(), key=lambda x: abs(ratio - x[1]))
    return closest[0]


def pick_from_batch(batch, index):
    """One item out of a batch of anything (IMAGE, MASK, LATENT), keeping the
    batch dimension. Negative indices count from the end (-1 is the last). The
    index is CLAMPED rather than raising, which suits a preview path: an
    out-of-range frame should show the nearest one, not kill a graph the user
    is in the middle of debugging."""
    n = batch.shape[0]
    i = index if index >= 0 else n + index
    return batch[max(0, min(i, n - 1)):][:1]


def load_lora_cached(lora_name):
    if lora_name == "None":
        return None

    lora_path = comfy_paths.get_full_path("loras", lora_name)
    if lora_path in _lora_cache:
        return _lora_cache[lora_path]

    lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
    _lora_cache[lora_path] = lora
    return lora


# H3-Tiny 17B (github.com/fuyi25/MiniMax-H3-Tiny) cut blocks 6-11, 13 and 15 of MiniMax H3's 50 and renumbered the
# rest 0-41 with NO retraining, so its block n holds the original block H3_TINY_KEPT[n]. Every H3 LoRA names the
# ORIGINAL numbers: unmapped, Tiny's block 6 gets the LoRA of cut block 6 and blocks 42-49 are dropped. A 42-block
# H3 is only ever Tiny (Cubric Studio MPI-1723), so any LoRA on it is renumbered; the cut blocks' keys are dropped.
H3_TINY_CUT = frozenset((6, 7, 8, 9, 10, 11, 13, 15))
H3_TINY_KEPT = tuple(b for b in range(50) if b not in H3_TINY_CUT)
_H3_TINY_NEW = {orig: new for new, orig in enumerate(H3_TINY_KEPT)}
_H3_BLOCK_KEY = re.compile(r"^((?:model\.)?(?:diffusion_model|transformer)\.blocks\.|lora_unet_blocks_)(\d+)([._].*)$")
_h3_tiny_lora_cache = {}


def _is_h3_tiny(model):
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None or not any(c.__name__ == "MiniMaxH3Model" for c in type(dm).__mro__):
        return False
    return len(dm.blocks) == len(H3_TINY_KEPT)


def remap_lora_h3_tiny(lora):
    """A full-H3 LoRA dict with its block keys renumbered to H3-Tiny's; cut blocks' keys dropped, others untouched."""
    out = {}
    for key, value in lora.items():
        m = _H3_BLOCK_KEY.match(key)
        if not m:
            out[key] = value
            continue
        block = int(m.group(2))
        if block in _H3_TINY_NEW:
            out[f"{m.group(1)}{_H3_TINY_NEW[block]}{m.group(3)}"] = value
    return out


# A pruned H3 reads the timestep as coordinates on a small basis of the time-embedding curve (`adaln_t_table`), and a
# pruned LoRA's adaln lora_A is cut for ONE such basis: the published ones (lightx2v's `pruned/` files) for the 8
# columns of Comfy-Org's ref2va, kept here. H3-Tiny ref2va has 16, the same 8 with columns 2, 4 and 7 SIGN-FLIPPED plus
# 8 near-zero ones: unfitted, core drops every adaln weight ("shape is invalid") yet still adds its bias half, and
# zero-padding alone would fit the shape and push three directions the wrong way (Cubric Studio MPI-2035).
_H3_CURVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3_adaln_curve_ref2va.safetensors")
_H3_ADALN_A = ".adaln_proj.linear.lora_A.weight"


def fit_lora_adaln(lora, table):
    """A pruned H3 LoRA dict with its adaln lora_A moved onto the model's own curve basis `table` [grid, k]."""
    keys = [k for k, v in lora.items() if k.endswith(_H3_ADALN_A) and v.shape[1] != table.shape[1]]
    if not keys:
        return lora
    curve = comfy.utils.load_torch_file(_H3_CURVE_FILE, safe_load=True)["adaln_t_table"].double()
    table = table.detach().cpu().double()
    if table.shape[0] != curve.shape[0] or any(lora[k].shape[1] != curve.shape[1] for k in keys):
        return lora
    # curve = table @ to_curve; rtol drops the near-zero columns, which hold only rounding noise
    to_curve = torch.linalg.pinv(table, rtol=1e-4) @ curve
    if (table @ to_curve - curve).norm() > 1e-3 * curve.norm():
        return lora
    out = dict(lora)
    for k in keys:
        a = lora[k]
        out[k] = (a.double() @ to_curve.T.to(a.device)).to(a.dtype)
    return out


def fit_lora_to_model(lora, model):
    """The LoRA dict to apply to `model`: as is, or renumbered and re-based when the model is H3-Tiny."""
    if not lora or not _is_h3_tiny(model):
        return lora
    table = getattr(model.model.diffusion_model, "adaln_t_table", None)
    width = 0 if table is None else table.shape[1]
    hit = _h3_tiny_lora_cache.get((id(lora), width))
    if hit is None or hit[0] is not lora:
        fitted = remap_lora_h3_tiny(lora)
        hit = (lora, fitted if table is None else fit_lora_adaln(fitted, table))
        _h3_tiny_lora_cache[(id(lora), width)] = hit
    return hit[1]


def wrap_in_underscores(s):
    # Remove any leading/trailing underscores
    cleaned = re.sub(r"^_*(.*?)_*$", r"\1", s.strip())
    cleaned = cleaned.replace(" ", "_")
    # Wrap the cleaned string in underscores
    return f"_{cleaned}_" if cleaned else ""


def pick_seeded_item(items, seed):
    # Picks an item from a list
    random.seed(seed)
    return random.choice(items)


def seeded_shuffle(items: list, seed: int) -> list:
    def hash_key(item, index):
        key = f"{seed}-{index}-{item}"
        h = hashlib.sha256(key.encode()).hexdigest()
        return int(h[:8], 16)  # Use first 8 hex digits for sorting

    return sorted(items, key=lambda item: hash_key(item, items.index(item)))


def probabilistic_shuffle(items: list, randomness: float, seed: int) -> list:
    assert 0.0 <= randomness <= 1.0, "randomness must be between 0.0 and 1.0"

    def hash_item(item, index):
        # Combine seed, index, and item into a unique string
        key = f"{seed}-{index}-{item}"
        # Create a deterministic hash
        h = hashlib.sha256(key.encode()).hexdigest()
        # Convert hash to float between 0.0 and 1.0
        return int(h[:8], 16) / 0xFFFFFFFF

    # Generate a score for each item based on its hash and randomness
    scored_items = [
        (item, hash_item(item, i) * randomness + i * (1 - randomness))
        for i, item in enumerate(items)
    ]

    # Sort by score
    scored_items.sort(key=lambda x: x[1])

    # Return reordered list
    return [item for item, _ in scored_items]


def get_random_bool(probability: float, seed: int):
    # Hash the seed to get a pseudo-random number
    hashed = (seed * 2654435761) & 0xFFFFFFFF
    # Normalize to [0.0, 1.0]
    rand_value = hashed / 0xFFFFFFFF
    # Compare against the probability threshold
    return rand_value < probability


def get_blacklist(prompt_list):
    blacklist = [
        word.strip()
        for entry in prompt_list
        for block in entry["blocks"]
        if block.strip()  # skip empty or whitespace-only blocks
        for word in block.split(",")
        if word.strip()  # skip empty words after splitting
    ]
    return sorted(set(blacklist))


def merge_unique_by_key(list1, list2, key="title"):
    # Merge 2 dicts based on a unique key
    seen_titles = {d[key] for d in list1}
    combined = list1 + [d for d in list2 if d[key] not in seen_titles]
    return combined


def resolve_in_comfy_dir(path, kinds=("input", "output", "temp")):
    """Resolve a user-typed path to a real path inside ComfyUI's own folders.

    A relative path is taken under the FIRST kind; an absolute path is accepted
    only when it already lives under one of them. Anything else returns None.
    This is the containment the registry reviewer requires: /prompt takes a
    workflow with no auth, so a free path widget must never reach the rest of
    the host (the 1.2.4-1.2.12 verdicts, see .claude/rules/registry-safety.md).
    """
    text = (path or "").strip().strip('"')
    if not text:
        return None
    getters = {
        "input": comfy_paths.get_input_directory,
        "output": comfy_paths.get_output_directory,
        "temp": comfy_paths.get_temp_directory,
    }
    bases = [os.path.realpath(getters[k]()) for k in kinds]
    candidate = text if os.path.isabs(text) else os.path.join(bases[0], text)
    real = os.path.realpath(candidate)
    for base in bases:
        try:
            if os.path.commonpath([base, real]) == base:
                return real
        except ValueError:  # different drives on Windows
            pass
    return None


def resolve_input_file(name):
    """Resolve a file widget value the way core LoadImage/LoadAudio do, contained.

    Accepts a name or subfolder path under input/ ("clip.mp4", "pasted/a.png"),
    core's annotated form ("clip.mp4 [output]"), or an absolute path that
    already lives inside input/, output/ or temp/. Anything else returns None
    (see resolve_in_comfy_dir). Remote engines upload into input/ and inject
    only the file name, which this resolves.
    """
    text = (name or "").strip().strip('"')
    if not text:
        return None
    if not os.path.isabs(text):
        try:
            text = comfy_paths.get_annotated_filepath(text)
        except Exception:  # newer ComfyUI raises on traversal itself
            return None
    return resolve_in_comfy_dir(text)


NONE_CHOICE = "None"

# A widget, so a host app can inject the file name straight into the loader.
PICKER_STRING_INPUT = (
    "STRING",
    {
        "default": "",
        "multiline": False,
        "tooltip": "File name inside ComfyUI's input/ folder, with its subfolder if it has one (an absolute path must be inside input/, output/ or temp/). Tried first; if it is empty or does not load, the picker is tried. Nothing loads only when both fail (picker on None).",
    },
)


def picker_choices(exts):
    """A picker's list: None first (so a new node loads nothing until told to),
    then the matching files in input/."""
    return [NONE_CHOICE] + list_input_files(exts)


def picked_names(picker, string):
    """What a picker node tries to load, in order: the `string` if filled, then
    the picker unless it is None. The node loads the first that works, so a
    stale or mistyped string still falls back to the picked file; an app that
    injects the file name saves its workflows with the picker on None."""
    text = (string or "").strip()
    names = [text] if text else []
    if picker not in (None, "", NONE_CHOICE):
        names.append(picker)
    return names


def list_input_files(exts):
    """Sorted names of the files directly in ComfyUI's input/ whose name ends
    in one of `exts` (lower-case, with the dot): the list a browse/upload
    combo shows."""
    base = comfy_paths.get_input_directory()
    try:
        names = os.listdir(base)
    except OSError:
        return []
    return sorted(
        n for n in names
        if n.lower().endswith(exts) and os.path.isfile(os.path.join(base, n))
    )


def find_ffmpeg():
    """Locate an ffmpeg executable, mirroring VHS_LoadVideoPath's resolution.

    ComfyUI portable does NOT ship ffprobe and rarely has either binary on
    PATH; what it does have is the ffmpeg bundled by imageio-ffmpeg (the same
    one VHS uses). So detect audio with ffmpeg, not ffprobe.

    Order: VHS_FORCE_FFMPEG_PATH env -> imageio-ffmpeg bundle -> PATH. Returns
    None if nothing is found.
    """
    forced = os.environ.get("VHS_FORCE_FFMPEG_PATH")
    if forced:
        return forced

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

    return shutil.which("ffmpeg")


def video_has_audio_stream(path):
    """Return True if the video file at `path` contains an audio stream.

    Uses ffmpeg (inspect-only here, encoder/GPU-agnostic) to read container
    metadata. ffmpeg with no output target errors out but prints the input's
    stream layout to stderr; an audio track shows up as a "Stream ... Audio:"
    line. Detection reads the FILE, not an AUDIO object, because lazy audio
    maps report not-None even when no audio track exists.

    Defaults to False if the path is missing, ffmpeg is unavailable, or the
    probe errors — safer to produce video-only output than to crash a workflow
    on a phantom audio input.
    """
    resolved = resolve_input_file(path)
    if not resolved or not os.path.exists(resolved):
        return False

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("[MpiNodes] no ffmpeg found; cannot check for audio")
        return False

    try:
        # `-i <file>` with no output makes ffmpeg dump stream info to stderr
        # and exit non-zero ("At least one output file must be specified") —
        # expected, we only want the printed stream layout.
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", resolved],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return "Audio:" in result.stderr
    except Exception as e:
        print(f"[MpiNodes] ffmpeg audio check failed for {resolved}: {e}")
        return False
