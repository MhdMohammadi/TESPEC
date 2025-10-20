def _blosc_opts(complevel=1, complib='blosc:zstd', shuffle='byte'):
    shuffle = 2 if shuffle == 'bit' else 1 if shuffle == 'byte' else 0
    compressors = ['blosclz', 'lz4', 'lz4hc', 'snappy', 'zlib', 'zstd']
    complib = ['blosc:' + c for c in compressors].index(complib)
    args = {
        'compression': 32001,
        'compression_opts': (0, 0, 0, 0, complevel, shuffle, complib),
    }
    if shuffle > 0:
        # Do not use h5py shuffle if blosc shuffle is enabled.
        args['shuffle'] = False
    return args

def normalization(ev_tensors, mode):
    if mode == None:
        return ev_tensors
    if mode == 'binary':
        return (ev_tensors >= 1).to(ev_tensors.dtype)
    if mode == 'normalization':
        return (ev_tensors / 10.0)
    raise NotImplementedError