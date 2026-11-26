"""Shared by the scripts: read metadata, quantize, run a DLC on the NPU with qnn-net-run (package qairt-tools)."""
import json
import os
import shutil
import subprocess

import numpy as np


def read_meta(folder):
    """→ (.dlc path, input tensor, list of output tensors) from the AI Hub Models metadata.json."""
    f = json.load(open(f"{folder}/metadata.json"))["model_files"][0]
    return f"{folder}/{f['filename']}", f["inputs"][0], f["outputs"]


def quantize(x, t):
    """float → uint8:  q = round(x / s) + z"""
    q = t["quantization_parameters"]
    return np.clip(np.round(x / q["scale"]) + q.get("zero_point", 0), 0, 255).astype(np.uint8)


def dequantize(q, t):
    """uint8 → float:  x = s · (q − z)"""
    p = t["quantization_parameters"]
    return p["scale"] * (q.astype(np.float32) - p.get("zero_point", 0))


def run(dlc, x):
    """Run tensor x (exact shape and dtype of the input) through the DLC on the NPU.
    native: files hold the tensor's own dtype (uint8 or float32), qnn-net-run does no quantization.
    → raw bytes of each output; the caller converts dtype and shape."""
    shutil.rmtree("tmp", ignore_errors=True)    # clear the previous run
    os.makedirs("tmp")
    x.tofile("tmp/in.raw")
    open("tmp/inputs.txt", "w").write(os.path.abspath("tmp/in.raw") + "\n")
    subprocess.run(["qnn-net-run", "--backend", "libQnnHtp.so", "--dlc_path", dlc, "--input_list", "tmp/inputs.txt",
                    "--output_dir", "tmp/out", "--use_native_input_files", "--use_native_output_files",
                    "--perf_profile", "burst"], check=True, stdout=subprocess.DEVNULL)
    d = "tmp/out/Result_0"
    return [open(f"{d}/{f}", "rb").read() for f in sorted(os.listdir(d))]
