"""Count how many singular values each GPT-2 attention matrix needs."""
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

N = 64  # length of each text
N_PARAGRAPH = 10


def energy(s):
    return np.cumsum(s ** 2) / np.sum(s ** 2)


def count90(s):
    return int(np.argmax(energy(s) >= 0.9)) + 1


def rank_k(A, k):
    U, s, Vt = np.linalg.svd(A)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


# test with small examples that were solved by hand
B = np.array([[1, 0], [0.5, 0.5]])
s = np.linalg.svd(B, compute_uv=False)
assert np.allclose(s, [1.144, 0.437], atol=1e-3)
assert np.allclose(energy(s)[0], 0.873, atol=1e-3)
assert np.isclose(np.linalg.norm(B - rank_k(B, 1)), s[1])
assert count90(np.ones(10)) == 9
assert count90(np.array([5.0, 0, 0])) == 1

if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained('gpt2')
    model = AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager')
    model.eval()

    # use 10 texts for the results and 10 more to repeat the test
    texts = open('paragraphs.txt', encoding='utf8').read().split('\n\n')
    ids = torch.tensor([tok(t)['input_ids'][:N] for t in texts])

    with torch.no_grad():
        out = model(ids, output_attentions=True)
    att = torch.stack(out.attentions, dim=1).double().numpy()
    assert np.allclose(att.sum(-1), 1, atol=1e-4)

    # check every matrix
    need = np.zeros(att.shape[:3])
    first = np.zeros(att.shape[:3])
    for p, l, h in np.ndindex(need.shape):
        s = np.linalg.svd(att[p, l, h], compute_uv=False)
        need[p, l, h] = count90(s)
        first[p, l, h] = energy(s)[0]
    token1 = att[:, :, :, 1:, 0].mean(-1)

    main, repeat = slice(0, N_PARAGRAPH), slice(N_PARAGRAPH, None)
    print('layer  need90  sigma1  token1  need90(repeat)')
    for l in range(12):
        print(f'{l + 1:5d} {need[main, l].mean():7.1f} {first[main, l].mean():7.2f} '
              f'{token1[main, l].mean():7.2f} {need[repeat, l].mean():7.1f}')

    need_head = need[main].mean(0)
    order = np.argsort(need_head, axis=None)
    print('all heads:', need_head.mean().round(1), ' need at most 3:', (need_head <= 3).sum(), ' always 1:', (need_head == 1).sum())
    for i in list(order[:3]) + list(order[-6:]):
        l, h = divmod(int(i), 12)
        A = att[main, l, h]
        itself = np.diagonal(A, 0, 1, 2)[:, 1:].mean()
        before = np.diagonal(A, -1, 1, 2).mean()
        print(f'layer {l + 1} head {h + 1}: need {need_head[l, h]:.1f}, itself {itself:.2f}, '
              f'before {before:.2f}, token1 {token1[main, l, h].mean():.2f}')

    # try shorter texts
    for n in (16, 32, 64):
        c = np.array([[count90(np.linalg.svd(att[p, l, h, :n, :n], compute_uv=False)) for h in range(12)]
                      for p in range(N_PARAGRAPH) for l in range(12)]).reshape(N_PARAGRAPH, 12, 12)
        print(f'{n} tokens: layers 1-5 {c[:, :5].mean():.1f}, layers 6-12 {c[:, 5:].mean():.1f}, '
              f'layer 5 head 12 {c[:, 4, 11].mean():.1f}')

    np.savez('attention_example.npz', att=att[0], tokens=tok.convert_ids_to_tokens(ids[0].tolist()))
    json.dump({'need': need_head.tolist(), 'sigma1': first[main].mean(0).tolist(),
               'token1': token1[main].mean(0).tolist(), 'need_repeat': need[repeat].mean(0).tolist()},
              open('results.json', 'w'))
