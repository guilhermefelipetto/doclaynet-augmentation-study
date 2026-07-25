# Ambiente

Como montar o ambiente de treino do zero. Faz parte do material suplementar
do artigo (MAC5768).

## Hardware usado
- CPU: Ryzen 9 9950X3D, 64 GB DDR5
- GPU: 2x NVIDIA RTX 3090 24 GB (Ampere, sm_86)
- Driver NVIDIA: 595.71.05

## Software
- Ubuntu 24.04, Python 3.9.25 (venv em `.venv/`, criada com `python3.9 -m venv .venv`)
- Nada é compilado do fonte: só wheels pré-compiladas, com o runtime CUDA
  embarcado (os toolkits CUDA instalados no sistema não são usados).

A escolha foi ficar na mesma versão de Detectron2 do paper do DocLayNet (0.6,
a última release oficial), com o torch correspondente da wheel:

| Pacote      | Versão        | Por quê |
|-------------|---------------|---------|
| torch       | 1.10.1+cu113  | CUDA 11.3 cobre sm_86 (3090) |
| torchvision | 0.11.2+cu113  | par do torch |
| detectron2  | 0.6+cu113     | wheel oficial p/ cu113/torch1.10 |
| numpy       | 1.23.5        | precisa ser <2 (torch 1.10 foi compilado contra numpy 1.x) |
| pillow      | 9.5.0         | precisa ser <10 (detectron2 0.6 usa APIs removidas no 10) |
| setuptools  | <70           | versões novas removeram o pkg_resources que o torch 1.10 importa |

Lista completa travada em `env/requirements.lock.txt`.

## Instalação

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install "pip==23.0.1" "setuptools<70" wheel
.venv/bin/python -m pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
.venv/bin/python -m pip install "numpy==1.23.5" "pillow==9.5.0" \
  opencv-python "pycocotools>=2.0.4"
.venv/bin/python -m pip install detectron2==0.6 \
  -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu113/torch1.10/index.html
```

Pra conferir que deu certo: `torch.cuda.is_available()` deve dar True e
`from detectron2 import _C` deve importar sem erro.
