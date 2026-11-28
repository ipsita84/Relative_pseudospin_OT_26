"""File locations of the code package: scripts in py/, data in json/ and npz/, run logs in log/, figures in png/, pickles in pkl/.
datafile(name) returns the path of a data file in the folder that corresponds to its extension, independently of the working directory."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FOLDER = {'.json': 'json', '.npz': 'npz', '.log': 'log', '.png': 'png', '.pkl': 'pkl'}


def datafile(name):
    folder = os.path.join(ROOT, _FOLDER[os.path.splitext(name)[1]])
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


FIGDIR = os.path.join(ROOT, 'png')
