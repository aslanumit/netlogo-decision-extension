"""From the teacher's rollout rewards to targets and labels, and the reliability of the teacher."""

import math
import random
import statistics

LABELS = ("left", "straight", "right")


def q_values(rewards, k=None, start=0):
    """Mean reward per action over rollouts start .. start + k (all rollouts if k is None)."""
    return [
        statistics.fmean(r[start : None if k is None else start + k]) for r in rewards
    ]


def standard_errors(rewards, k=None):
    """Standard error of each action's mean reward over the first k rollouts."""
    out = []
    for r in rewards:
        r = r[:k] if k is not None else r
        out.append(
            statistics.stdev(r) / math.sqrt(len(r)) if len(r) > 1 else float("nan")
        )
    return out


def died(reward, death_penalty, length, discount):
    """Whether the animal died in a rollout with this reward.

    A death in step t adds death_penalty * discount ** t to the reward, so the smallest penalty is
    the one of the last step. Half of that is far below any reward without a death.
    """
    return reward <= death_penalty * discount ** (length - 1) / 2


def softmax(q, tau):
    """softmax(q / tau)."""
    top = max(q)
    weights = [math.exp((v - top) / tau) for v in q]
    total = sum(weights)
    return [w / total for w in weights]


def best(q):
    """Index of the largest value; the first one on an exact tie."""
    return max(range(len(q)), key=lambda i: (q[i], -i))


def best_labels(q):
    """All best actions: more than one if their values are equal (up to rounding)."""
    top = max(q)
    return [name for name, v in zip(LABELS, q, strict=True) if top - v < 1e-9]


def choose_label(q, rule, tau, rng):
    """The training label of an example: 'argmax', or 'sample' from softmax(q / tau).

    'argmax' draws among equally good actions, as the extension does. Always taking the first of
    them would teach the model to go left.
    """
    if rule == "argmax":
        return rng.choice(best_labels(q))
    if rule == "sample":
        return rng.choices(LABELS, weights=softmax(q, tau))[0]
    raise ValueError(f"unknown label rule: {rule}")


def is_clear(rewards, sigmas=3.0):
    """Whether the best action beats the second by more than `sigmas` standard errors."""
    q = q_values(rewards)
    se = standard_errors(rewards)
    order = sorted(range(len(q)), key=lambda i: -q[i])
    a, b = order[0], order[1]
    return q[a] - q[b] > sigmas * math.hypot(se[a], se[b])


def split_half_agreement(examples, k):
    """How often two disjoint sets of k rollouts per action agree on the best action.

    examples: per example, the rewards per action (at least 2 * k rollouts each).
    Returns (share over all examples, share over clear examples, number of clear examples);
    "clear" is judged on all rollouts of an example.
    """
    same = clear = clear_same = 0
    for rewards in examples:
        if min(len(r) for r in rewards) < 2 * k:
            raise ValueError(f"an example has fewer than {2 * k} rollouts per action")
        agree = best(q_values(rewards, k, 0)) == best(q_values(rewards, k, k))
        same += agree
        if is_clear(rewards):
            clear += 1
            clear_same += agree
    n = len(examples)
    return same / n, (clear_same / clear if clear else float("nan")), clear


def mean_regret(examples, k, reference):
    """What choosing by the first k rollouts costs, judged by the last `reference` rollouts.

    Per example: the reference Q of the reference's best action minus the reference Q of the
    action that the first k rollouts name. The two groups of rollouts must not overlap.
    Returns the mean over the examples.
    """
    total = 0.0
    for rewards in examples:
        if min(len(r) for r in rewards) < k + reference:
            raise ValueError(
                f"an example has fewer than {k + reference} rollouts per action"
            )
        judge = [statistics.fmean(r[-reference:]) for r in rewards]
        total += max(judge) - judge[best(q_values(rewards, k, 0))]
    return total / len(examples)


def rng_for(seed, example_id):
    """A random generator that depends only on the seed and the example."""
    return random.Random(f"{seed}:{example_id}")
