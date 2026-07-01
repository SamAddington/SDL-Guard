# Threat model

SDL-Guard uses a grey-box adversary model.

## Adversary can

- Write fabricated or corrupted observations into the data stream.
- Perturb the world model's belief over the response surface.
- Query the deployed world model to reconstruct it.
- Modify stored scientific records after the fact.
- In the adaptive attack, know the intent-monitor threshold and shape perturbations to stay below it.

## Adversary cannot

- Modify the runtime symbolic safety predicate.
- Modify the commanded actuator coordinates after the symbolic shield evaluates them.
- Forge cryptographic record signatures without the signing key.
- Know the random seed or the exact physics-anchor set used by the intent monitor.

## Important interpretation rule

The symbolic shield can achieve 100% unsafe-action prevention only under this stated adversary model. This does not mean the entire system is perfectly secure. It means the attacker can corrupt beliefs and records, but not the final safety predicate or actuator command evaluated by the shield.
