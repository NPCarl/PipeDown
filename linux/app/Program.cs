using PipeDown.Dsp;
using System.IO.MemoryMappedFiles;
using System.Text.Json;
using System.Runtime.InteropServices;

// One owner for inference, settings changes and enrollment. Never route training PCM.
using var processor = new VoiceIsolationProcessor();
if (!processor.DeepFilterNet.IsNativeLoaded || !processor.RnNoise.IsNativeLoaded ||
    !processor.CamEncoder.IsLoaded || !processor.TseEngine.IsModelLoaded)
{
    Console.Error.WriteLine($"{processor.DeepFilterNet.Diagnostics} / RNNoise={processor.RnNoise.IsNativeLoaded} / {processor.CamEncoder.Diagnostics} / {processor.TseEngine.ModelDiagnostics}");
    return 2;
}

const int samples = 512;
float[] input = new float[samples], output = new float[samples];
short[] pcm = new short[samples];
if (args is ["--check"])
{
    foreach (var preset in new[] {IsolationPreset.SelectiveHearing, IsolationPreset.FullMuzzle, IsolationPreset.PoliteNod})
    {
        var test = new FilterSettings();
        test.ApplyPreset(preset);
        processor.UpdateSettings(test);
        for (int n = 0; n < 100; n++)
        {
            for (int i=0; i<samples; i++) input[i] = .1f*MathF.Sin(.04f*(n*samples+i));
            processor.Process(input, output, 0, 0);
            if (output.Any(x => !float.IsFinite(x))) return 3;
        }
        if (!processor.Telemetry.IsDeepFilterNetActive ||
            (test.AiRnNoiseEnabled && !processor.Telemetry.IsRnNoiseActive)) return 4;
    }
    Console.WriteLine("AI libraries and 300 audio blocks passed");
    return 0;
}

var path = args.Single();
var profiles = File.Exists(path) ? JsonSerializer.Deserialize<Profiles>(File.ReadAllBytes(path))! : new Profiles();
processor.LoadSavedProfiles(profiles.Voice, profiles.Target, profiles.Blocked);
using var reader = new BinaryReader(Console.OpenStandardInput());
using var writer = new BinaryWriter(Console.OpenStandardOutput());

MemoryMappedViewAccessor? camShm = null;
ulong camSeq = 0;
float[]? lastCamRef = null;
try
{
    var mmf = MemoryMappedFile.CreateFromFile("/dev/shm/pipedown_campp_emb_v1", FileMode.OpenOrCreate, null, 8 + 512 * 4);
    camShm = mmf.CreateViewAccessor(0, 8 + 512 * 4);
}
catch { }

void Reply(string message)
{
    var t = processor.Telemetry;
    var emb = processor.CamEncoder.LastLiveEmbedding;
    if (camShm != null && emb != null && !ReferenceEquals(emb, lastCamRef) && emb.Length == 512)
    {
        lastCamRef = emb;
        camSeq++;
        camShm.Write(0, camSeq);
        camShm.WriteArray(8, emb, 0, 512);
        camSeq++;
        camShm.Write(0, camSeq);
    }
    byte[] json = JsonSerializer.SerializeToUtf8Bytes(new {
        message, target = processor.TseEngine.IsEnrolled,
        blocked = profiles.Blocked.VoiceSlotCount,
        state = t.IsEcoSleeping ? "Eco idle" : t.SpeakerStatus.ToString(),
        match = float.IsFinite(t.TargetSimilarity) ? t.TargetSimilarity : 0f,
        progress = processor.IsRecordingEnrollment ? processor.EnrollmentProgress : 0f,
        in_db = float.IsFinite(t.InputDb) ? t.InputDb : -70f,
        out_db = float.IsFinite(t.OutputDb) ? t.OutputDb : -70f,
        gate = float.IsFinite(t.GateGainLinear) ? t.GateGainLinear : 1f,
        speaking = t.IsUserSpeaking,
        tse = t.IsNeuralTseActive
    });
    writer.Write(json.Length);
    writer.Write(json);
}

void Save()
{
    string tmp = path + ".new";
    File.WriteAllBytes(tmp, JsonSerializer.SerializeToUtf8Bytes(profiles));
    File.Move(tmp, path, true);
}

Reply("Ready");
writer.Flush();
int tail = 0;
while (true)
{
    int length;
    try { length = reader.ReadInt32(); } catch (EndOfStreamException) { break; }
    if (length < 0 || length > 32768) return 5;
    string message = "";
    if (length > 0)
    {
        var request = JsonSerializer.Deserialize<Request>(reader.ReadBytes(length))!;
        var f = request.Config;
        var custom = f.Clone();
        f.ApplyPreset(f.ActivePreset);
        if (request.ManualDynamics)
        {
            f.VoiceSmoothingAgc = Math.Clamp(custom.VoiceSmoothingAgc, 0f, 1f);
            f.SilenceCleanup = Math.Clamp(custom.SilenceCleanup, 0f, 1f);
            f.NeuralVoiceIsolation = Math.Clamp(custom.NeuralVoiceIsolation, .1f, 1f);
        }
        f.ApplyTonePreset(f.TonePreset);
        if (!f.UniversalVoiceMode && !processor.TseEngine.IsEnrolled)
            throw new InvalidOperationException("Enroll My Voice first.");
        processor.UpdateSettings(f);
        if (request.Action is "target" or "blocked" && !processor.IsRecordingEnrollment)
        {
            bool block = request.Action == "blocked";
            if (block && profiles.Blocked.VoiceSlotCount >= 4) message = "All four slots are full.";
            else processor.StartVoiceEnrollmentRecording(block ? EnrollmentRole.BlockedMute : EnrollmentRole.TargetKeep, 10f, block);
        }
        if (request.Action == "cancel")
        {
            processor.CancelEnrollmentRecording();
            tail = 100;
            message = "Recording discarded";
        }
    }
    reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(pcm.AsSpan()));
    for (int i=0; i<samples; i++) input[i] = pcm[i]/32768f;
    processor.Process(input, output, 0, 0);
    if (processor.IsRecordingEnrollment)
    {
        tail = 100;
        if (processor.EnrollmentProgress >= 1f)
        {
            var result = processor.FinishVoiceEnrollment();
            message = result.Message;
            if (result.Success)
            {
                if (result.Role == EnrollmentRole.TargetKeep)
                {
                    profiles.Voice = result.TargetTse;
                    profiles.Voice.WarmupVoice16k = [];
                    profiles.Target = result.Embedding;
                }
                else profiles.Blocked = result.Embedding;
                Save();
                processor.LoadSavedProfiles(profiles.Voice, profiles.Target, profiles.Blocked);
            }
        }
    }
    if (tail > 0) { Array.Clear(pcm); tail--; }
    else for (int i=0; i<samples; i++)
        pcm[i] = float.IsFinite(output[i]) ? (short)Math.Clamp(output[i]*32768f,-32768f,32767f) : (short)0;
    Reply(message);
    writer.Write(MemoryMarshal.AsBytes(pcm.AsSpan()));
    writer.Flush();
}
return 0;

record Request(FilterSettings Config, string Action, bool ManualDynamics = false);
sealed class Profiles
{
    public NeuralVoiceEnrollment Voice { get; set; } = new();
    public SpeakerEmbeddingProfile Target { get; set; } = new();
    public SpeakerEmbeddingProfile Blocked { get; set; } = new();
}
