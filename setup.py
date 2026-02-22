import snntorch as snn
from snntorch import utils
# Temporal Dynamics
from snntorch import spikegen
import torch
import os

# Need this to dowmlaod the MNIST dataset
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import snntorch.spikeplot as splt
from IPython.display import HTML

print(f"PyTorch Version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU available")


# Training Parameters
batch_size=128
data_path='/tmp/data/mnist'
num_classes = 10  # MNIST has 10 output classes

# Torch Variables
dtype = torch.float

# Define a transform
transform = transforms.Compose([
            transforms.Resize((28,28)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize((0,), (1,))])

mnist_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)

# For quick testing, we can use a subset of the data. In practice, you would want to use the ful
subset = 10
mnist_train = utils.data_subset(mnist_train, subset)

train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)


# Iterate through minibatches
data = iter(train_loader)
data_it, targets_it = next(data)

# Spiking Data
num_steps = 100
spike_data = spikegen.rate(data_it, num_steps=num_steps)

spike_data_sample = spike_data[:, 0, 0]
fig, ax = plt.subplots()
anim = splt.animator(spike_data_sample, fig, ax)

ffmpeg_dir = r'C:\Users\scivi\anaconda3\envs\mechinterp\Library\bin'
os.environ['PATH'] = ffmpeg_dir + os.pathsep + os.environ['PATH']
plt.rcParams['animation.ffmpeg_path'] = os.path.join(ffmpeg_dir, 'ffmpeg.exe')

HTML(anim.to_html5_video())