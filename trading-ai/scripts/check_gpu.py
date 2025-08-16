import importlib, traceback
try:
    spec = importlib.util.find_spec('torch')
    if spec is None:
        print('torch_not_installed')
    else:
        import torch
        print('torch_version:', torch.__version__)
        try:
            cuda_avail = torch.cuda.is_available()
        except Exception as e:
            cuda_avail = False
        print('cuda_available:', cuda_avail)
        if cuda_avail:
            try:
                print('cuda_device_count:', torch.cuda.device_count())
                print('cuda_device_name_0:', torch.cuda.get_device_name(0))
            except Exception:
                traceback.print_exc()
except Exception:
    traceback.print_exc()
