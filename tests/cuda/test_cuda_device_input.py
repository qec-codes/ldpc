"""Resident CUDA-array protocol, stream ordering and binding ownership."""
import ctypes as ct
import gc
import threading
import weakref

import numpy as np
import pytest
import ldpc
from _helpers import EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, decoder_named

pytestmark=pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


@pytest.fixture(scope='module')
def cuda():
    for name in ('libcudart.so.13','libcudart.so.12'):
        try: lib=ct.CDLL(name);break
        except OSError: pass
    else: pytest.skip('CUDA runtime unavailable')
    signatures={
        'cudaGetDeviceCount':([ct.POINTER(ct.c_int)],ct.c_int),
        'cudaMalloc':([ct.POINTER(ct.c_void_p),ct.c_size_t],ct.c_int),
        'cudaFree':([ct.c_void_p],ct.c_int),
        'cudaMemcpy':([ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int],ct.c_int),
        'cudaMemsetAsync':([ct.c_void_p,ct.c_int,ct.c_size_t,ct.c_void_p],ct.c_int),
        'cudaStreamCreateWithFlags':([ct.POINTER(ct.c_void_p),ct.c_uint],ct.c_int),
        'cudaStreamSynchronize':([ct.c_void_p],ct.c_int),
        'cudaStreamDestroy':([ct.c_void_p],ct.c_int),
        'cudaDeviceSynchronize':([],ct.c_int),
    }
    for name,(args,result) in signatures.items():
        f=getattr(lib,name);f.argtypes=args;f.restype=result
    count=ct.c_int()
    if lib.cudaGetDeviceCount(ct.byref(count)) or not count.value: pytest.skip('CUDA GPU unavailable')
    return lib


def ok(code): assert code==0, f'CUDA status {code}'


class DeviceArray:
    def __init__(self,cuda,host,stream=None):
        self.cuda=cuda;self.shape=host.shape;self.size=host.size;self.stream=stream
        self.pointer=ct.c_void_p();self.imports=0;self.override={};self.on_import=None
        if self.size:
            ok(cuda.cudaMalloc(ct.byref(self.pointer),self.size))
            ok(cuda.cudaMemcpy(self.pointer,ct.c_void_p(host.ctypes.data),self.size,1))
            # Pageable H2D may return before its DMA; this fixture advertises
            # completed initialisation even when its later producer is different.
            ok(cuda.cudaStreamSynchronize(None))
    @property
    def __cuda_array_interface__(self):
        self.imports+=1
        if self.on_import: self.on_import()
        return {**dict(shape=self.shape,typestr='|u1',data=(self.pointer.value or 0,False),
                       version=3,stream=self.stream),**self.override}
    def put(self,host):
        host=np.ascontiguousarray(np.broadcast_to(np.uint8(host),self.shape))
        if self.size:ok(self.cuda.cudaMemcpy(self.pointer,ct.c_void_p(host.ctypes.data),self.size,1))
        ok(self.cuda.cudaStreamSynchronize(None))
    def get(self):
        out=np.empty(self.shape,dtype=np.uint8)
        if self.size:ok(self.cuda.cudaMemcpy(ct.c_void_p(out.ctypes.data),self.pointer,self.size,2))
        return out
    def __del__(self):
        if getattr(self,'pointer',None) and self.pointer.value:
            self.cuda.cudaFree(self.pointer);self.pointer=ct.c_void_p()


def decoder(repair='lsd',precision='f32',graph=True,posteriors=True):
    h=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]],dtype=np.uint8)
    logical=np.array([[1,0,1,0],[0,1,0,1]],dtype=np.uint8)
    cls={None:EnsembleBpDecoder,'lsd':EnsembleBpLsdDecoder,
         'osd':EnsembleBpOsdDecoder}[repair]
    # Two routes are held equal under the deterministic cutoff, named.
    return cls(h,backend='cuda',precision=precision,channel_probs=[.1,.2,.05,.3],
               ensemble_size=2,max_iterations=3,chunk_shots=33,use_cuda_graph=graph,
               collect_posteriors=posteriors,logical_observables=logical,
               member_cutoff='complete_round')


@pytest.mark.parametrize('repair',[None,'lsd','osd'])
@pytest.mark.parametrize('precision',['f32','f64','i8','i16'])
@pytest.mark.parametrize('graph',[False,True])
def test_resident_matches_host(cuda,repair,precision,graph):
    # A second decoder answers from host arrays; the resident one replays the same two arrays on other shots.
    d,host=decoder(repair,precision,graph),decoder(repair,precision,graph)
    rng=np.random.default_rng(4925)
    for shots in (0,1,7,33,1):
        for logical in (False,True):
            source=DeviceArray(cuda,np.zeros((shots,3),np.uint8))
            out=DeviceArray(cuda,np.zeros((shots,2 if logical else 4),np.uint8))
            for replay in range(3):
                syndromes=other_shots(source,rng)
                want=host.batch_decode(syndromes) if logical else host.batch_decode_correction(syndromes)
                out.put(POISON)
                d.batch_decode_device_into(source,out,logical=logical)
                np.testing.assert_array_equal(out.get(),want)
                assert_published(d,published(host))
            assert source.imports==out.imports==3


PUBLISHED=('batch_posteriors','batch_converged','batch_satisfied','batch_selected_members',
           'lsd_invocations','osd_invocations')
POISON=0xAB


def published(d): return {k:np.array(getattr(d,k),copy=True) for k in PUBLISHED}


def assert_published(d,want):
    for k,v in published(d).items():np.testing.assert_array_equal(v,want[k],err_msg=k)


def other_shots(source,rng):
    """New shots in the bytes of ``source``, none of them the shot that the array held there."""
    flips=rng.integers(1,8,size=(source.shape[0],1))>>np.arange(3)&1
    syndromes=source.get()^flips.astype(np.uint8)
    source.put(syndromes)
    return syndromes


def test_default_refusal_keeps_output_and_readbacks(cuda):
    d=decoder();out=DeviceArray(cuda,np.zeros((2,4),np.uint8))
    d.batch_decode_device_into(DeviceArray(cuda,np.ones((2,3),np.uint8)),out)
    before=published(d);out=DeviceArray(cuda,np.full((2,4),0xAB,np.uint8))
    bad=DeviceArray(cuda,np.array([[0,1,0],[1,2,0]],np.uint8))
    with pytest.raises(ValueError,match='binary'):d.batch_decode_device_into(bad,out)
    assert (out.get()==0xAB).all()
    assert_published(d,before)


@pytest.mark.parametrize('repair',[None,'lsd','osd'])
@pytest.mark.parametrize('precision',['f32','f64','i8','i16'])
@pytest.mark.parametrize('graph',[False,True])
def test_deferred_matches_default(cuda,repair,precision,graph):
    d,host=decoder(repair,precision,graph),decoder(repair,precision,graph)
    rng=np.random.default_rng(1406)
    for shots in (0,1,7,33):
        source=DeviceArray(cuda,np.zeros((shots,3),np.uint8))
        for logical in (False,True):
            out=DeviceArray(cuda,np.zeros((shots,2 if logical else 4),np.uint8))
            # Alternate the two modes on the same arrays: each has its own graph key.
            for defer in (False,True,False,True):
                syndromes=other_shots(source,rng)
                want=host.batch_decode(syndromes) if logical else host.batch_decode_correction(syndromes)
                out.put(POISON)
                d.batch_decode_device_into(source,out,logical=logical,defer_validation=defer)
                np.testing.assert_array_equal(out.get(),want)
                assert_published(d,published(host))


@pytest.mark.parametrize('repair',[None,'lsd','osd'])
@pytest.mark.parametrize('graph',[False,True])
def test_deferred_nonbinary_raises_after_call(cuda,repair,graph):
    d=decoder(repair,graph=graph)
    syndromes=np.random.default_rng(77).integers(0,2,size=(7,3),dtype=np.uint8)
    want=d.batch_decode_correction(syndromes)
    source=DeviceArray(cuda,syndromes);out=DeviceArray(cuda,np.full_like(want,POISON))
    d.batch_decode_device_into(source,out,defer_validation=True)
    np.testing.assert_array_equal(out.get(),want)
    for value in (2,255):
        for index in (0,syndromes.size//2,syndromes.size-1):
            bad=syndromes.copy();bad.flat[index]=value
            with pytest.raises(ValueError,match='binary'):
                d.batch_decode_device_into(DeviceArray(cuda,bad),out,defer_validation=True)
            # The same arrays replay their cached deferred graph on the bad bytes.
            source.put(bad)
            with pytest.raises(ValueError,match='binary'):
                d.batch_decode_device_into(source,out,defer_validation=True)
            source.put(syndromes);out.put(POISON)
            d.batch_decode_device_into(source,out,defer_validation=True)
            np.testing.assert_array_equal(out.get(),want)


@pytest.mark.parametrize('repair',[None,'lsd','osd'])
def test_deferred_matches_default_with_work_counters(cuda,repair):
    # The flag bytes follow the work record and its alignment padding.
    h=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]],dtype=np.uint8)
    cls={None:EnsembleBpDecoder,'lsd':EnsembleBpLsdDecoder,
         'osd':EnsembleBpOsdDecoder}[repair]
    d,host=(cls(h,backend='cuda',channel_probs=[.1,.2,.05,.3],ensemble_size=2,max_iterations=3,
                chunk_shots=7,collect_statistics=True,member_cutoff='complete_round') for _ in range(2))
    rng=np.random.default_rng(5)
    source=DeviceArray(cuda,np.zeros((7,3),np.uint8));out=DeviceArray(cuda,np.zeros((7,4),np.uint8))
    for defer in (False,True,False,True):
        syndromes=other_shots(source,rng)
        want=host.batch_decode_correction(syndromes)
        out.put(POISON)
        d.batch_decode_device_into(source,out,defer_validation=defer)
        np.testing.assert_array_equal(out.get(),want)
        assert_published(d,published(host));assert d.counters is not None and d.counters==host.counters


def test_deferred_multi_block_check_sees_last_byte(cuda):
    h=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]],dtype=np.uint8)
    d=EnsembleBpLsdDecoder(h,backend='cuda',channel_probs=[.1,.2,.05,.3],
                           ensemble_size=2,max_iterations=3,chunk_shots=1400,
                           member_cutoff='complete_round')
    syndromes=np.random.default_rng(8).integers(0,2,size=(1400,3),dtype=np.uint8)
    assert syndromes.size>4096
    want=d.batch_decode(syndromes)
    source=DeviceArray(cuda,syndromes);out=DeviceArray(cuda,np.zeros_like(want))
    bad=syndromes.copy();bad[-1,-1]=2
    with pytest.raises(ValueError,match='binary'):
        d.batch_decode_device_into(DeviceArray(cuda,bad),out,defer_validation=True)
    d.batch_decode_device_into(source,out,defer_validation=True)
    np.testing.assert_array_equal(out.get(),want)


def test_protocol_refusals_recover(cuda):
    d=decoder();source=DeviceArray(cuda,np.ones((2,3),np.uint8));out=DeviceArray(cuda,np.zeros((2,4),np.uint8))
    invalid=[({'version':2},'v3'),({'typestr':'<f4'},'uint8'),({'strides':(4,1)},'contiguous'),
             ({'strides':(3,-1)},'contiguous'),({'stream':0},'stream 0'),({'mask':object()},'masked'),
             ({'shape':(2,4)},'shape'),({'shape':(6,)},'two-dimensional')]
    for changes,message in invalid:
        source.override=changes
        with pytest.raises((ValueError,RuntimeError),match=message):d.batch_decode_device_into(source,out)
    source.override={}
    out.override={'data':(out.pointer.value,True)}
    with pytest.raises((ValueError,RuntimeError),match='writable'):d.batch_decode_device_into(source,out)
    out.override={'data':(source.pointer.value,False)}
    with pytest.raises((ValueError,RuntimeError),match='overlap'):d.batch_decode_device_into(source,out)
    out.override={}
    host=np.ones((2,3),np.uint8);source.override={'data':(host.ctypes.data,False)}
    with pytest.raises((ValueError,RuntimeError),match='device'):d.batch_decode_device_into(source,out)
    source.override={}
    for value in (2,255):
        bad=DeviceArray(cuda,np.full((2,3),value,np.uint8))
        with pytest.raises((ValueError,RuntimeError),match='binary'):d.batch_decode_device_into(bad,out)
    d.batch_decode_device_into(source,out)
    np.testing.assert_array_equal(out.get(),d.batch_decode_correction(np.ones((2,3),np.uint8)))
    # An automatic chunk_shots composes a resident batch as a host call of its kind: at most
    # 2,048 shots for physical rows or posteriors, else what free memory holds.
    h=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]],np.uint8);logical=np.array([[1,0,1,0],[0,1,0,1]],np.uint8)
    make=lambda **o:ldpc.BpLsdDecoder(h,backend='cuda',channel_probs=[.1,.2,.05,.3],max_iterations=3,
                                       logical_observables=logical,**o)
    big,wide=DeviceArray(cuda,np.ones((4096,3),np.uint8)),DeviceArray(cuda,np.zeros((4096,2),np.uint8))
    with pytest.raises(ValueError,match='exceed chunk_shots'):
        make(collect_posteriors=True).batch_decode_device_into(big,wide,logical=True)
    make().batch_decode_device_into(big,wide,logical=True)  # the default publishes no posteriors
    np.testing.assert_array_equal(wide.get(),make().batch_decode(np.ones((4096,3),np.uint8)))


def test_delayed_streams_and_reentrant_import(cuda):
    d=decoder();stream=ct.c_void_p();ok(cuda.cudaStreamCreateWithFlags(ct.byref(stream),1))
    source=DeviceArray(cuda,np.zeros((7,3),np.uint8),stream.value)
    out=DeviceArray(cuda,np.zeros((7,4),np.uint8),stream.value)
    wanted=d.batch_decode_correction(np.ones((7,3),np.uint8))
    gate=threading.Event();entered=threading.Event()
    callback_type=ct.CFUNCTYPE(None,ct.c_void_p)
    @callback_type
    def wait(_): entered.set();gate.wait(5)
    launch=cuda.cudaLaunchHostFunc;launch.argtypes=[ct.c_void_p,callback_type,ct.c_void_p];launch.restype=ct.c_int
    try:
        ok(launch(stream,wait,None));ok(cuda.cudaMemsetAsync(source.pointer,1,source.size,stream))
        ok(cuda.cudaMemsetAsync(out.pointer,255,out.size,stream))
        assert entered.wait(2)
        def reenter():
            with pytest.raises(RuntimeError,match='already in use'):d.warm(1)
        source.on_import=reenter
        timer=threading.Timer(.025,gate.set);timer.start()
        d.batch_decode_device_into(source,out)
        timer.join();np.testing.assert_array_equal(out.get(),wanted)
        assert source.imports==out.imports==1
    finally:
        gate.set();ok(cuda.cudaStreamSynchronize(stream));ok(cuda.cudaStreamDestroy(stream))


def test_no_shots(cuda):
    d=decoder()
    source=DeviceArray(cuda,np.zeros((0,3),np.uint8));out=DeviceArray(cuda,np.zeros((0,4),np.uint8))
    d.batch_decode_device_into(source,out)
    assert np.asarray(d.batch_posteriors).size==0


def test_window_lease_and_independent_owner(cuda):
    from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan
    h=np.eye(2,dtype=np.uint8)
    inner=ldpc.OsdDecoder(h,channel_probs=[.1,.1],backend='cuda')
    window=SlidingWindowDecoder(_SlidingWindowPlan(h,[0,1],window=2),lambda *_:inner,channel_probs=[.1,.1])
    source=DeviceArray(cuda,np.ones((1,2),np.uint8));out=DeviceArray(cuda,np.zeros((1,2),np.uint8))
    with pytest.raises((ValueError,RuntimeError),match='window'):
        inner.batch_decode_device_into(source,out)
    other=ldpc.OsdDecoder(h,channel_probs=[.1,.1],backend='cuda')
    other.batch_decode_device_into(source,out)
    np.testing.assert_array_equal(out.get(),[[1,1]])
    del window;gc.collect();out.put(POISON)
    inner.batch_decode_device_into(source,out)
    np.testing.assert_array_equal(out.get(),[[1,1]])


def test_foreign_context_and_extent(cuda):
    driver=ct.CDLL('libcuda.so.1')
    signatures={
        'cuCtxCreate_v2':[ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int],
        'cuCtxPopCurrent_v2':[ct.POINTER(ct.c_void_p)],
        'cuCtxDestroy_v2':[ct.c_void_p],
        'cuStreamCreate':[ct.POINTER(ct.c_void_p),ct.c_uint],
        'cuStreamDestroy_v2':[ct.c_void_p],
    }
    for name,args in signatures.items():
        f=getattr(driver,name);f.argtypes=args;f.restype=ct.c_int
    d=decoder();source=DeviceArray(cuda,np.ones((2,3),np.uint8));out=DeviceArray(cuda,np.zeros((2,4),np.uint8))
    context=ct.c_void_p();foreign_stream=ct.c_void_p();popped=ct.c_void_p()
    ok(driver.cuCtxCreate_v2(ct.byref(context),0,0))
    try:
        ok(driver.cuStreamCreate(ct.byref(foreign_stream),1))
        with pytest.raises((ValueError,RuntimeError),match='context'):
            d.batch_decode_device_into(source,out)
    finally:ok(driver.cuCtxPopCurrent_v2(ct.byref(popped)))
    try:
        source.override={'stream':foreign_stream.value}
        with pytest.raises((ValueError,RuntimeError),match='context'):
            d.batch_decode_device_into(source,out)
    finally:
        source.override={};ok(driver.cuStreamDestroy_v2(foreign_stream));ok(driver.cuCtxDestroy_v2(context))
    # One allocated byte cannot back the six-byte declared input extent.
    tiny=DeviceArray(cuda,np.ones((1,1),np.uint8));tiny.override={'shape':(2,3)}
    with pytest.raises((ValueError,RuntimeError),match='allocation'):
        d.batch_decode_device_into(tiny,out)
    d.batch_decode_device_into(source,out)


def test_owner_kept_alive_and_other_thread(cuda):
    from concurrent.futures import ThreadPoolExecutor
    d=decoder();source=DeviceArray(cuda,np.ones((2,3),np.uint8));out=DeviceArray(cuda,np.zeros((2,4),np.uint8))
    reference=d.batch_decode_correction(np.ones((2,3),np.uint8))
    entered=threading.Event();release=threading.Event();alive=weakref.ref(source)
    def pause(): entered.set();assert release.wait(5)
    source.on_import=pause
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(d.batch_decode_device_into,source,out)
        assert entered.wait(5)
        del source;gc.collect();assert alive() is not None
        with pytest.raises(RuntimeError,match='already in use'):d.batch_decode_correction(np.ones((2,3),np.uint8))
        release.set();pending.result(timeout=5)
    gc.collect();assert alive() is None
    np.testing.assert_array_equal(out.get(),reference)


@pytest.mark.parametrize('checks,bits',[(0,0),(0,4),(3,0),(3,4)])
def test_zero_width_device_rows(cuda,checks,bits):
    d=ldpc.OsdDecoder(np.zeros((checks,bits),np.uint8),channel_probs=[.1]*bits,
                       backend='cuda',logical_observables=np.zeros((1,bits),np.uint8))
    for shots in (1,3):
        host=np.zeros((shots,checks),np.uint8);source=DeviceArray(cuda,host)
        for logical in (False,True):
            wanted=d.batch_decode(host) if logical else d.batch_decode_correction(host)
            out=DeviceArray(cuda,np.zeros_like(wanted))
            d.batch_decode_device_into(source,out,logical=logical)
            np.testing.assert_array_equal(out.get(),wanted)


@pytest.mark.parametrize('family,precision',[
    (family,precision) for family in ('BpDecoder','BpOsdDecoder','BpLsdDecoder')
    for precision in ('f32','f64','i8','i16')]+[
    (family,precision) for family in ('OsdDecoder','LsdDecoder') for precision in ('f32','f64')])
def test_other_central_families(cuda,family,precision):
    h=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]],np.uint8)
    logical=np.array([[1,0,1,0]],np.uint8)
    options=dict(channel_probs=[.1,.2,.05,.3],backend='cuda',precision=precision,
                 chunk_shots=7,logical_observables=logical,collect_posteriors=True)
    standalone=family in ('OsdDecoder','LsdDecoder')
    if not standalone:options.update(max_iterations=3,schedule='SerialHorizontalCheckwise')
    d=decoder_named(family)(h,**options)
    target=np.random.default_rng(2492).integers(0,2,(7,3),dtype=np.uint8)
    for project in (False,True):
        want=d.batch_decode(target) if project else d.batch_decode_correction(target)
        prior=np.array(d.batch_posteriors,copy=True)
        source=DeviceArray(cuda,target);out=DeviceArray(cuda,np.zeros_like(want))
        d.batch_decode_device_into(source,out,logical=project)
        np.testing.assert_array_equal(out.get(),want)
        np.testing.assert_array_equal(d.batch_posteriors,prior)
        deferred=DeviceArray(cuda,np.full_like(want,0xAB))
        d.batch_decode_device_into(source,deferred,logical=project,defer_validation=True)
        np.testing.assert_array_equal(deferred.get(),want)
        np.testing.assert_array_equal(d.batch_posteriors,prior)
