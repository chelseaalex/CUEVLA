"""RoboTwin 2.0 policy client: query scheduling, timestamped execution and causal history (Appendix D loop).

Every control step: (1) reset on a new episode/instruction and evaluate the forced/event/neural rules;
(2) on a query, request a corrected chunk and commit it to the bank, otherwise bypass the policy;
(3) issue the ensembled command and append [s_t; u_{t-1}] to the rolling history.
"""

from collections import deque
import cv2
import numpy as np
from ..paths import REPO, add_backbone_to_path
from .config import HISTORY
from .executor import INVERSE, ORDER, TimestampEnsembler, normalize, unnormalize
from .gate import QueryScheduler, load_gate, thumbnails

CAMERAS = ['head_camera', 'left_camera', 'right_camera']


class ModelClient:
    def __init__(self, args):
        add_backbone_to_path()
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
        self.client = WebsocketClientPolicy(args.get('host', '127.0.0.1'), int(args.get('port', 8765)))
        gate = load_gate(REPO/args['gate']) if args.get('gate') else None
        self.scheduler = QueryScheduler(gate, maximum_gap=int(args.get('maximum_gap', 8)))
        self.ensemble = TimestampEnsembler()
        self.history = deque(maxlen=HISTORY)
        self.instruction = None
        self.reset('')

    def reset(self, instruction):
        response = self.client.predict_action(dict(type='reset'))
        if not response.get('ok'):
            raise RuntimeError(response)
        self.scheduler.reset()
        self.ensemble.reset()
        self.history.clear()
        self.instruction, self.previous = instruction, None
        self.steps = self.queries = 0

    def causal_history(self, step):
        rows = [None]*(HISTORY-len(self.history))+list(self.history)
        return np.stack([np.zeros(29, np.float32) if r is None else np.r_[r[1], np.float32((r[0]-step)/(HISTORY-1))]
                         for r in rows]).astype(np.float32)

    def step(self, example, step):
        if example['lang'] != self.instruction:
            self.reset(example['lang'])
        state = normalize(np.asarray(example['state'])[ORDER], 'state')
        small = thumbnails(example['image'])
        previous = np.zeros(14, np.float32) if self.previous is None else self.previous
        self.history.append((int(step), np.r_[state, previous].astype(np.float32)))
        query, _ = self.scheduler.decide(step, state, small, example['lang'], self.previous, self.ensemble)
        if query:
            images = [cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA) for image in example['image']]
            payload = dict(examples=[dict(image=images, state=state.reshape(1, -1), lang=example['lang'],
                                          causal_history=self.causal_history(step))], do_sample=False)
            response = self.client.predict_action(payload)
            if not response.get('ok'):
                raise RuntimeError(response)
            chunk = response['data']['normalized_actions'][0]
            self.ensemble.add(step, unnormalize(chunk))
            self.scheduler.commit(step, state, small, example['lang'], chunk)
            self.queries += 1
        action = self.ensemble.command(step)
        self.previous = normalize(action, 'action')
        self.scheduler.issued(step, self.previous)
        self.steps += 1
        return action[INVERSE]


def get_model(usr_args):
    return ModelClient(usr_args)


def reset_model(model):
    model.reset('')


def eval(TASK_ENV, model, observation):
    example = dict(lang=str(TASK_ENV.get_instruction()), image=[observation['observation'][c]['rgb'] for c in CAMERAS],
                   state=observation['joint_action']['vector'])
    TASK_ENV.take_action(model.step(example, TASK_ENV.take_action_cnt))
