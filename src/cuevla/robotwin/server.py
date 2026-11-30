"""Websocket policy server: frozen TurboVLA + trained adapter, one query per request."""

import argparse
import asyncio
from pathlib import Path
import numpy as np
import torch
from ..paths import WORK, add_backbone_to_path
from .backbone import load_policy
from .config import HISTORY, HORIZON
from .model import Runner


async def serve(args):
    add_backbone_to_path()
    import websockets.asyncio.server
    from deployment.model_server.tools import msgpack_numpy
    runner = Runner(load_policy())
    runner.adapter.load_state_dict(torch.load(args.adapter, map_location='cpu', weights_only=False)['adapter'])
    runner.adapter.eval()
    metadata = dict(action_horizon=HORIZON, action_dim=14)

    async def handle(socket):
        packer = msgpack_numpy.Packer()
        await socket.send(packer.pack(metadata))
        async for raw in socket:
            request = msgpack_numpy.unpackb(raw)
            try:
                if request.get('type', 'infer') == 'reset':
                    data = dict(ok=True)
                else:
                    item, = request.get('payload', request)['examples']
                    state = np.asarray(item['state'], np.float32).reshape(14)
                    history = np.asarray(item['causal_history'], np.float32)
                    if history.shape != (HISTORY, 29):
                        raise ValueError('Expected an 8x29 causal history window')
                    data = dict(normalized_actions=runner.predict(item['image'], item['lang'], state, history)[None])
                answer = dict(ok=True, status='ok', data=data, request_id=request.get('request_id', 'default'))
            except Exception as error:
                answer = dict(ok=False, status='error', error=dict(message=str(error)))
            await socket.send(packer.pack(answer))

    async with websockets.asyncio.server.serve(handle, args.host, args.port, compression=None,
                                               max_size=None, ping_interval=None) as server:
        print('SERVER_READY', args.port, flush=True)
        await server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, default=WORK/'training/adapter.pt')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(4)
    asyncio.run(serve(args))
