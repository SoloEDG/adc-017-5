"""Deterministic small CPU workloads for parser, native kernel, trainer, and reporting."""
import io
import json
import math
import random
import resource
import statistics
import time

from alignlab.data import encode_samples,read_samples
from alignlab.fixtures import generate
from alignlab.kernel import align,directional
from alignlab.metrics import report
from alignlab.train import Model,score,step


def measure(fn, repeats=7):
    expected=fn()
    times=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        got=fn()
        times.append(time.perf_counter_ns()-start)
        assert got==expected
    return expected,{"median_ns":statistics.median(times),"times_ns":times}


def run():
    rng=random.Random(17)
    frames=1536
    vocab=12
    target=tuple(1+i%(vocab-1) for i in range(112))
    logits=tuple(tuple(rng.randrange(-60,61)/8 for _ in range(vocab)) for _ in range(frames))
    alignment,kernel=measure(lambda:align(logits,target))
    assert alignment.feasible
    max_mass_error=max(abs(math.fsum(row)-1) for row in alignment.posterior)
    assert max_mass_error<1e-9

    directional_vocab=16
    directional_target=tuple(
        1+(i//2)%(directional_vocab-1) for i in range(192)
    )
    directional_logits=tuple(
        tuple(rng.randrange(-60,61)/8 for _ in range(directional_vocab))
        for _ in range(frames)
    )
    directions=tuple(
        tuple(
            tuple(rng.choice((-1.0,0.0,1.0)) for _ in range(directional_vocab))
            for _ in range(frames)
        )
        for _ in range(4)
    )
    directional_result,directional_timing=measure(
        lambda:directional(directional_logits,directional_target,directions)
    )
    assert directional_result.feasible
    assert len(directional_result.response)==4
    assert all(
        abs(math.fsum(row))<1e-9
        for matrix in directional_result.response for row in matrix
    )

    data=list(generate(seed=17,count=320,time=31,width=4,vocab=5))
    wire=encode_samples(data)
    replay,ingest=measure(lambda:list(read_samples(io.BytesIO(wire),chunk_size=37)))
    assert replay==data
    model=Model.initialize(4,5,17)
    single,one=measure(lambda:step(model,data,1))
    parallel,three=measure(lambda:step(model,data,3))
    assert single==parallel
    evaluated,stats=measure(lambda:report(score(model,row) for row in data))
    print(json.dumps({"native":{"frames":frames,"target":len(target),"vocab":vocab,"rss_raw":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                "posterior_mass_error":max_mass_error,**kernel},
                     "directional":{"frames":frames,"target":len(directional_target),
                                    "vocab":directional_vocab,"directions":len(directions),
                                    **directional_timing},
                     "corpus":{"samples":len(data),"wire_bytes":len(wire),"parse":ingest,
                               "trainer_1":one,"trainer_3":three,"exact_equal":True,
                               "report":stats,"report_samples":evaluated["global"]["samples"]}},indent=2))


if __name__=="__main__":
    run()
