"""Reference-gap sampling affects batch membership, independent of models and loss terms."""

from types import SimpleNamespace

import numpy as np
import pytest

from alframework.ml_interfaces.hippynn.gap_sampling import gap_batches, training_bins, training_loader


def test_absolute_reference_gap_in_ev_includes_edges_in_the_higher_interval():
    settings = dict(pair=[0, 2], gap_edges_eV=[0.25, 0.5])
    states = [dict(energy_db_name=key) for key in ('lower', 'unused', 'upper')]
    train = dict(lower=np.full((5, 1), 10.), upper=np.array([10., 10.25, 9.5, 11., 8.]))
    np.testing.assert_array_equal(training_bins(train, states, settings, 2.), [0, 0, 1, 2, 2])
    train['upper'][1] = np.nan
    with pytest.raises(ValueError, match='nonfinite reference gaps'):
        training_bins(train, states, settings, 2.)


@pytest.mark.parametrize('size', [4, 8, 12])
def test_scheduled_batches_cycle_through_shuffled_rows_before_reuse(size):
    bins = np.repeat([0, 1, 2], [6, 12, 10])

    def draw(seed):
        return list(gap_batches(bins, [2, 1, 1], size, np.random.default_rng(seed)))

    batches = draw(77)
    assert sum(map(len, batches)) == len(bins)
    for batch in batches:
        assert len(set(batch)) == len(batch)
        assert np.bincount(bins[batch]).tolist() == [len(batch) // 2, len(batch) // 4, len(batch) // 4]
    order = np.concatenate(batches)
    assert np.array_equal(order, np.concatenate(draw(77)))
    assert not np.array_equal(order, np.concatenate(draw(78)))
    # At a batch boundary after two full cycles, each of the six small gaps has appeared twice.
    first_cycles = np.concatenate(batches[:24 // size])
    small = first_cycles[bins[first_cycles] == 0]
    assert np.bincount(small).tolist() == [2] * 6


def test_sparse_bins_redistribute_by_weight_and_never_repeat_within_a_batch():
    # Bin 0 supplies only one row, bin 1 none. The other two split the remaining nine places 2:1.
    bins = np.repeat([0, 2, 3], [1, 19, 10])
    for batch in gap_batches(bins, [4, 10, 2, 1], 10, np.random.default_rng(19)):
        assert len(set(batch)) == 10
        assert np.bincount(bins[batch]).tolist() == [1, 0, 6, 3]
    only = list(gap_batches(bins, [1, 2, 1, 1], 64, np.random.default_rng(23)))
    assert len(only) == 1 and sorted(only[0]) == list(range(len(bins)))


def test_fractional_shares_still_sample_each_bin_with_single_row_batches():
    bins = np.repeat([0, 1, 2], 500)
    order = np.concatenate(list(gap_batches(bins, [2, 1, 1], 1, np.random.default_rng(42))))
    np.testing.assert_allclose(np.bincount(bins[order]) / len(order), [.5, .25, .25], atol=.04)


@pytest.mark.parametrize('n, sizes', [(3, [4]), (11, [8, 4]), (13, [8, 8]), (16, [8, 8])])
def test_distributed_padding_preserves_global_batch_shares_and_equal_rank_lengths(n, sizes):
    bins = np.arange(n) % 2
    batches = list(gap_batches(bins, [1, 1], 8, np.random.default_rng(10), replicas=4))
    assert [len(batch) for batch in batches] == sizes
    for batch in batches:
        assert len(set(batch)) == min(n, len(batch))
        if n >= 4:
            assert np.bincount(bins[batch]).tolist() == [len(batch) // 2] * 2


def test_single_device_minibatches_reshuffle_every_epoch_without_torch_distributed(monkeypatch):
    torch = pytest.importorskip("torch")
    # A build with USE_DISTRIBUTED=0 exposes is_available but has no process-group API.
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    monkeypatch.delattr(torch.distributed, "is_initialized", raising=False)
    loader = torch.utils.data.DataLoader(torch.arange(40), batch_size=4)
    bins = np.repeat([0, 1], [8, 32])
    weighted = training_loader(SimpleNamespace(dataloader_kwargs={}), loader, bins, {"gap_weights": [1, 1]}, seed=17)
    epochs = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        for _ in range(2):
            batches = [batch.numpy() for batch in weighted]
            assert len(batches) == 10
            for batch in batches:
                assert sorted(bins[batch]) == [0, 0, 1, 1]
            epochs.append(set(np.concatenate(batches)))
    # Each epoch has places for 20 of the 32 wide gaps. A new order within the bin changes which ones it sees.
    assert epochs[0] != epochs[1]
