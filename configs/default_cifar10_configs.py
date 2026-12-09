# Adapted from yang-song/score_sde_pytorch (Apache-2.0). Modified by Shumpei
# Sakuragi, 2026: only the fields the score networks read are kept (the
# training, sampling, evaluation and optimizer settings were removed).
import ml_collections
import device_utils


def get_default_configs():
  config = ml_collections.ConfigDict()
  config.training = training = ml_collections.ConfigDict()
  training.continuous = True

  # data
  config.data = data = ml_collections.ConfigDict()
  data.dataset = 'CIFAR10'
  data.image_size = 32
  data.random_flip = True
  data.centered = False
  data.uniform_dequantization = False
  data.num_channels = 3

  # model
  config.model = model = ml_collections.ConfigDict()
  model.sigma_min = 0.01
  model.sigma_max = 50
  model.num_scales = 1000
  model.beta_min = 0.1
  model.beta_max = 20.
  model.dropout = 0.1
  model.embedding_type = 'fourier'

  config.seed = 42
  config.device = device_utils.get_device()

  return config
