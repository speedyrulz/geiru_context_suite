"""Stub of ComfyUI's folder_paths: output / input folders and get_save_image_path (as upstream)."""
import os

output_directory = os.path.abspath("output")
input_directory = os.path.abspath("input")


def set_output_directory(path):
    global output_directory
    output_directory = path


def get_output_directory():
    return output_directory


def set_input_directory(path):
    global input_directory
    input_directory = path


def get_input_directory():
    return input_directory


def is_within_directory(directory, target):
    try:
        directory = os.path.realpath(directory)
        target = os.path.realpath(target)
        return os.path.commonpath([directory, target]) == directory
    except ValueError:
        return False


def get_save_image_path(filename_prefix, output_dir, image_width=0, image_height=0):
    def map_filename(filename):
        prefix_len = len(os.path.basename(filename_prefix))
        prefix = filename[:prefix_len + 1]
        try:
            digits = int(filename[prefix_len + 1:].split(".")[0].split("_")[0])
        except ValueError:
            digits = 0
        return digits, prefix

    subfolder = os.path.dirname(os.path.normpath(filename_prefix))
    filename = os.path.basename(os.path.normpath(filename_prefix))
    full_output_folder = os.path.join(output_dir, subfolder)
    if not is_within_directory(output_dir, full_output_folder):
        raise Exception("**** ERROR: Saving image outside the output folder is not allowed.")
    try:
        counter = max(filter(lambda a: os.path.normcase(a[1][:-1]) == os.path.normcase(filename) and a[1][-1] == "_",
                             map(map_filename, os.listdir(full_output_folder))))[0] + 1
    except ValueError:
        counter = 1
    except FileNotFoundError:
        os.makedirs(full_output_folder, exist_ok=True)
        counter = 1
    return full_output_folder, filename, counter, subfolder, filename_prefix
