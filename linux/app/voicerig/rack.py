"""Post-isolation 48 kHz CPU rack. One instance per live session or audition."""
from pathlib import Path
import subprocess

import numpy as np

DEFAULTS = dict(RigOn=False, RigRadio=False, RigReact=False, RigDrive=.18, RigSpace=.14,
                RigActor=False, RigPreserve=False, RigPTT=False, RigSub=0.,
                RigBed=0, RigBedLevel=.25, RigCustomIR=False)
RATE = 48000
MAX_IR = 2 * RATE
# Published as a single immutable snapshot after both hop sizes are prepared.
_custom = {}


def _partition(ir, n):
    samples = np.pad(ir, (0, (-len(ir)) % n))
    parts = np.fft.rfft(samples.reshape(-1,n), 2*n, axis=1)
    parts.setflags(write=False)
    return parts


def load_ir(path):
    """Call from a background loader. Never opens files on the audio thread."""
    global _custom
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise ValueError('Select a local WAV impulse response.')
    try:
        decoded = subprocess.run([
            'ffmpeg','-nostdin','-v','error','-protocol_whitelist','file',
            '-f','wav','-i',str(src),'-t','2.01','-ac','1','-ar',str(RATE),
            '-f','f32le','pipe:1'
        ], capture_output=True, timeout=12, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('Could not decode impulse response. Check FFmpeg and the WAV file.') from exc
    ir = np.frombuffer(decoded.stdout, '<f4').astype(float)
    if not ir.size or not np.isfinite(ir).all() or np.max(np.abs(ir)) < 1e-7:
        raise ValueError('The impulse response is empty, silent or invalid.')
    truncated = len(ir) > MAX_IR
    ir = ir[:MAX_IR]
    if truncated:
        ir[-960:] *= np.linspace(1,0,960)
    # Bound peak frequency gain so tonal resonances cannot dominate the mix.
    gain = max(np.linalg.norm(ir), np.max(np.abs(np.fft.rfft(ir, 2*MAX_IR))) / 4)
    if gain < 1e-7:
        raise ValueError('No usable reflections in the first two seconds.')
    ir /= gain
    _custom = {n: _partition(ir,n) for n in (480,512)}
    return f'{len(ir)/RATE:.2f} s · 48 kHz mono' + (' · trimmed to 2 s' if truncated else '')


class Rack:
    def __init__(self, size):
        self.n = n = size // 2
        # Windowed FIR, 320–3400 Hz. Keep the previous input for overlap-save.
        t = np.arange(-160, 161)
        def lowpass(hz):
            f = 2 * hz / RATE
            return f * np.sinc(f*t)
        fir = (lowpass(3400)-lowpass(320))*np.hanning(len(t))
        self.band = np.fft.rfft(fir, 2*n)
        self.previous = np.zeros(n)
        # Deterministic early reflections and a diffuse decay, partitioned by hop.
        t = np.arange(36*n)/RATE
        ir = np.random.default_rng(17).normal(size=len(t))*np.exp(-10*t)
        ir[t < .019] = 0
        ir /= np.linalg.norm(ir)
        ir[[1008, 1536, 2208, 5856, 11040]] += [.55, -.38, .25, .84, .46]
        self.room = _partition(ir,n)
        self.kernel = self.room
        self.history = np.zeros(((MAX_IR+n-1)//n,n+1),dtype=complex)
        self.tail = np.zeros(n)
        self.ramp = np.linspace(0,1,n)
        self.time = np.arange(n)/RATE
        self.pitch_buf = np.zeros(1920)
        self.bed_gain = np.zeros(3)
        self.noise_tail = np.zeros(240)
        rng = np.random.default_rng(61)
        self.clicks = []
        for freq in (1620.,920.):
            burst = .037*np.sin(2*np.pi*freq*self.time)+.025*rng.standard_normal(n)
            self.clicks.append(burst*np.exp(-400*self.time))
        self.reset()

    @property
    def tail_blocks(self):
        return len(self.kernel)

    def _clear_room(self):
        self.history[:len(self.kernel)].fill(0)
        self.tail.fill(0)
        self.head = 0

    def reset(self):
        # Clear every retained input, including long IR history after changing presets.
        if self.kernel is not self.room:
            self._clear_room()
        self.kernel = self.room
        self._clear_room()
        self.previous.fill(0)
        self.pitch_buf.fill(0)
        self.bed_gain.fill(0)
        self.noise_tail.fill(0)
        self.rng = np.random.default_rng(150)
        self.radio = self.drive = self.space = self.envelope = 0.
        self.pitch = self.sub_phase = self.sub_amp = self.dry_ratio = 0.
        self.whisper = self.growl = 0.
        self.ptt_hold = self.burst_hold = self.clock = 0
        self.burst_age = RATE  # First onset cannot be a repeated burst.
        self.was_loud = self.has_voice = self.active = False
        self.last_register = 'quiet'

    def _register(self, x, rms):
        """Estimate periodicity and pitch, not a semantic emotion classifier."""
        self.pitch_buf[:-self.n] = self.pitch_buf[self.n:]
        self.pitch_buf[-self.n:] = x
        self.pitch = 0.
        self.burst_age += self.n
        self.burst_hold = max(0, self.burst_hold-self.n)
        if rms < .0016:
            self.was_loud = False
            return 'quiet'
        # 40 ms at 12 kHz. Normalized autocorrelation favors the first strong
        # pitch peak, even when the fundamental is weaker than a harmonic.
        y = self.pitch_buf.reshape(-1,4).mean(axis=1)
        y -= y.mean()
        power = np.concatenate(([0.],np.cumsum(y*y)))
        corr = np.correlate(y,y,'full')[len(y)-1:len(y)+202]
        count = len(corr)
        score = 2*corr / (power[-1:-count-1:-1] + power[-1]-power[:count]+1e-10)
        peaks = np.flatnonzero((score[1:-1]>=score[:-2]) & (score[1:-1]>score[2:]))+1
        peaks = peaks[peaks>=26]
        if peaks.size:
            best = score[peaks].max()
            if best >= .50:
                lag = peaks[score[peaks]>=best*.90][0]
                self.pitch = 12000./lag
        zcr = np.mean(x[1:]*x[:-1]<0.)
        loud = rms > .045
        if loud and not self.was_loud:
            if .055*RATE <= self.burst_age <= .26*RATE:
                self.burst_hold = int(.14*RATE)
            self.burst_age = 0
        self.was_loud = loud
        if self.burst_hold:
            return 'burst'
        if rms < .032 and (not self.pitch or zcr>.14):
            return 'whisper'
        if not self.pitch or zcr>.18:
            return 'unvoiced'
        if loud and self.pitch < 138:
            return 'growl'
        return 'voiced'

    def _soundstage(self, x, rms, bed, level):
        # Fade between beds and reduce ambience under speech. Do not open the
        # soundstage on an entirely silent session or after a privacy reset.
        self.has_voice |= rms > .002
        if not self.has_voice or (not bed and not self.bed_gain.any()):
            return
        duck = 1/(1+min(4., max(0., (rms-.006)*90)))
        target = min(1.,max(0.,level))*.085*duck
        t = self.time+self.clock/RATE
        self.clock = (self.clock+self.n) % (RATE*100)
        noise = self.rng.standard_normal(self.n)
        sums = np.cumsum(np.concatenate((self.noise_tail,noise)))
        def smooth(length):
            return (sums[-self.n:]-sums[-self.n-length:-length])/np.sqrt(length)
        for i,old in enumerate(self.bed_gain):
            dest = target if bed==i+1 else 0.
            gain = old+(dest-old)*(.25 if dest<old and dest else .046)
            if gain<1e-6 and not dest:
                self.bed_gain[i] = 0.
                continue
            if i==0:
                # Broad rain hiss over a softer low-frequency wash.
                layer = (.35*noise+.48*smooth(8)+.45*smooth(95))*(.8+.2*np.sin(2*np.pi*.31*t))
            elif i==1:
                layer = .22*smooth(45)+.65*np.sin(2*np.pi*89*t)+.24*np.sin(2*np.pi*178.6*t)
            else:
                layer = (.8*smooth(235)-.5*smooth(85))*(.78+.22*np.sin(2*np.pi*.17*t))
            x += layer*(old+(gain-old)*self.ramp)
            self.bed_gain[i] = gain
        self.noise_tail[:] = noise[-240:]

    def _convolve(self, x, kernel):
        if kernel is not self.kernel:
            self._clear_room()
            self.kernel = kernel
            self._clear_room()
        # A circular bank avoids shifting an entire 2-second history per hop.
        k = len(kernel)
        h = self.head = (self.head-1) % k
        self.history[h] = np.fft.rfft(x,2*self.n)
        spectrum = np.einsum('ij,ij->j', self.history[h:k],kernel[:k-h])
        if h:
            spectrum += np.einsum('ij,ij->j', self.history[:h],kernel[k-h:])
        wet = np.fft.irfft(spectrum)
        result = wet[:self.n]+self.tail
        self.tail[:] = wet[self.n:]
        return result

    def process(self, pcm, cfg):
        if not cfg.get('RigOn'):
            if self.active:
                self.reset()
            return pcm
        self.active = True
        x = np.frombuffer(pcm, '<i2').astype(float)/32768
        rms = np.sqrt(np.mean(x*x))
        drive = cfg.get('RigDrive', 0.)
        space = cfg.get('RigSpace', 0.)
        if cfg.get('RigReact'):
            drive += .6*np.clip((rms-.08)/.20, 0, 1)
            if .002 < rms < .04:
                space += .4*(1-rms/.04)
        sub = cfg.get('RigSub',0.)
        actor = cfg.get('RigActor')
        preserve = cfg.get('RigPreserve')
        if actor or preserve or sub:
            self.last_register = self._register(x,rms)
        else:
            self.last_register = 'quiet'
            self.pitch_buf.fill(0)
            self.was_loud = False
            self.burst_hold = 0
            self.burst_age = RATE
            self.pitch = 0.
        self.whisper = max(float(self.last_register=='whisper'), self.whisper*.92) if actor else 0.
        self.growl = max(float(self.last_register=='growl'), self.growl*.88) if actor else 0.
        drive += .75*self.growl
        space += .72*self.whisper
        drive, space = np.clip([drive, space], 0, 1)
        radio = float(cfg.get('RigRadio', False))
        dry = x.copy() if preserve or self.dry_ratio else None
        band = np.fft.irfft(np.fft.rfft(np.concatenate((self.previous,x)))*self.band)[self.n:]
        self.previous[:] = x
        x += (band-x)*(self.radio+(radio-self.radio)*self.ramp)
        self.envelope = max(float(rms), self.envelope*.94)
        amount = self.drive+(drive-self.drive)*self.ramp
        strength = 1+amount*min(96., 4./max(.02,self.envelope))
        grit = np.tanh(strength*x)*min(.75,2.7*self.envelope)
        x += (grit-x)*amount
        if sub or self.sub_amp:
            amp = min(.24, rms*sub*1.4) if self.pitch and rms>.003 else 0.
            phase = self.sub_phase + np.pi*self.pitch*self.time
            x += np.sin(phase)*(self.sub_amp+(amp-self.sub_amp)*self.ramp)
            self.sub_phase = (self.sub_phase+np.pi*self.pitch*self.n/RATE)%(2*np.pi)
            self.sub_amp = amp
        if dry is not None:
            # Preserve expressions from the already isolated stream only.
            target = .85 if preserve and self.last_register in ('whisper','unvoiced','burst') else 0.
            ratio = max(target,self.dry_ratio*.78) if preserve else 0.
            if ratio < .001:
                ratio = 0.
            x += (dry-x)*(self.dry_ratio+(ratio-self.dry_ratio)*self.ramp)
            self.dry_ratio = ratio
        if radio and cfg.get('RigPTT'):
            before = self.ptt_hold
            self.ptt_hold = int(.16*RATE) if rms>.009 else max(0, before-self.n)
            if bool(before) != bool(self.ptt_hold):
                x += self.clicks[int(bool(before))]
        else:
            self.ptt_hold = 0
        kernel = _custom.get(self.n) if cfg.get('RigCustomIR') else self.room
        if kernel is None:
            kernel,space = self.room,0.
        wet = self._convolve(x,kernel)
        mix = self.space+(space-self.space)*self.ramp
        x = x*(1-.70*mix) + wet*.78*mix
        self._soundstage(x,rms,cfg.get('RigBed',0),cfg.get('RigBedLevel',.25))
        peak = np.abs(x)
        hot = peak > .78
        x[hot] = np.sign(x[hot])*(.78+.21*np.tanh((peak[hot]-.78)/.21))
        self.radio, self.drive, self.space = radio, drive, space
        return np.clip(np.rint(x*32768), -32768, 32767).astype('<i2').tobytes()
