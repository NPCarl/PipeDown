// PipeDown Studio • Linux native PipeWire bridge. MIT.
// Both callbacks and stdin are serialized on the PipeWire main loop.
// Only the small PCM pipes cross into the DSP process. Never wait on it.
#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/utils/result.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static struct pw_main_loop *loop;
static struct pw_stream *input, *output;
// Burst capacity, never a minimum prebuffer. Keep the graph quantum separate.
#define CAPACITY 16384u
static int16_t ring[CAPACITY];
static uint32_t head, tail;
static void quit_loop(void *unused);
static int ack_fd;
static bool skip_capture;
static void boundary(void *data, int fd, uint32_t events) {
    char cmd, buf[4096];
    if (read(fd, &cmd, 1) != 1) { quit_loop(NULL); return; }
    // Serialized with receive_pcm, capture and publish on this same main loop.
    while (read(STDIN_FILENO, buf, sizeof(buf)) > 0) {}
    tail = head;
    skip_capture = true;
    // Do not flush the server-owned output buffers. Keep publishing silence.
    if (pw_stream_flush(input, false) < 0 ||
        write(ack_fd, &cmd, 1) != 1) quit_loop(NULL);
}
static void quit_loop(void *unused) { pw_main_loop_quit(loop); }
static void on_signal(void *unused, int sig) { quit_loop(NULL); }

static void state(void *data, enum pw_stream_state old, enum pw_stream_state now, const char *error) {
    if (now == PW_STREAM_STATE_ERROR ||
        (now == PW_STREAM_STATE_UNCONNECTED && old >= PW_STREAM_STATE_PAUSED)) {
        fprintf(stderr, "PipeWire stream ended: %s\n", error ? error : "disconnected");
        quit_loop(NULL);
    }
}

static void receive_pcm(void *data, int fd, uint32_t events) {
    int16_t chunk[2048];
    ssize_t n = read(fd, chunk, sizeof(chunk));
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) return;
    if (n <= 0 || (n & 1)) { quit_loop(NULL); return; }
    // Discard output while no app has a recording stream open.
    if (pw_stream_get_state(output, NULL) != PW_STREAM_STATE_STREAMING) {
        tail = head;
        return;
    }
    for (int i = 0; i < n/2; i++) ring[(head++) & (CAPACITY-1)] = chunk[i];
    if (head-tail > CAPACITY) tail = head-CAPACITY;
}

static void capture(void *data) {
    struct pw_buffer *b = pw_stream_dequeue_buffer(input);
    if (!b) return;
    struct spa_data *d = &b->buffer->datas[0];
    uint32_t off = SPA_MIN(d->chunk->offset, d->maxsize);
    uint32_t bytes = SPA_MIN(d->chunk->size, d->maxsize-off) & ~1u;
    if (skip_capture) skip_capture = false;
    else if (d->data && bytes) {
        ssize_t sent = write(STDOUT_FILENO, (uint8_t *)d->data + off, bytes);
        if (sent < 0 && errno != EAGAIN && errno != EINTR) quit_loop(NULL);
    }
    pw_stream_queue_buffer(input,b);
}

static void publish(void *data) {
    struct pw_buffer *b = pw_stream_dequeue_buffer(output);
    if (!b) return;
    struct spa_data *d = &b->buffer->datas[0];
    uint32_t count = SPA_MIN(b->requested ? b->requested : 512, d->maxsize/2);
    if (!d->data) count = 0;
    int16_t *samples = d->data;
    for (uint32_t i = 0; i < count; i++)
        samples[i] = tail != head ? ring[(tail++) & (CAPACITY-1)] : 0;
    d->chunk->offset = 0;
    d->chunk->stride = 2;
    d->chunk->size = count * 2;
    b->size = count;
    pw_stream_queue_buffer(output,b);
}

static const struct pw_stream_events mic_events = {
    PW_VERSION_STREAM_EVENTS, .state_changed=state, .process=capture
};
static const struct pw_stream_events out_events = {
    PW_VERSION_STREAM_EVENTS, .state_changed=state, .process=publish
};

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    signal(SIGPIPE,SIG_IGN);
    pw_init(NULL,NULL);
    loop = pw_main_loop_new(NULL);
    if (!loop) return 3;
    struct pw_loop *l = pw_main_loop_get_loop(loop);
    const char *latency = strcmp(argv[2],"safe")==0 ? "1024/48000" : "512/48000";
    struct pw_properties *src = pw_properties_new(
        PW_KEY_NODE_NAME, "pipedown_capture", PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Capture", PW_KEY_MEDIA_ROLE, "Communication",
        PW_KEY_TARGET_OBJECT, argv[1], "node.dont-reconnect","true",
        "node.dont-fallback","true", PW_KEY_NODE_LATENCY,latency,NULL);
    struct pw_properties *dst = pw_properties_new(
        PW_KEY_NODE_NAME,"pipedown_mic", PW_KEY_NODE_DESCRIPTION,"PipeDown_Microphone",
        PW_KEY_MEDIA_CLASS,"Audio/Source", PW_KEY_MEDIA_TYPE,"Audio",
        PW_KEY_MEDIA_CATEGORY,"Capture", PW_KEY_NODE_LATENCY,latency,
        "node.virtual","true","priority.session","1",NULL);
    input = pw_stream_new_simple(l,"PipeDown capture",src,&mic_events,NULL);
    output = pw_stream_new_simple(l,"PipeDown Microphone",dst,&out_events,NULL);
    if (!input || !output) return 4;
    uint8_t buf[1024];
    struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(buf,sizeof(buf));
    const struct spa_pod *fmt = spa_format_audio_raw_build(&builder, SPA_PARAM_EnumFormat,
        &SPA_AUDIO_INFO_RAW_INIT(.format=SPA_AUDIO_FORMAT_S16_LE,.rate=48000,
                                  .channels=1,.position={SPA_AUDIO_CHANNEL_MONO}));
    if (fcntl(1,F_SETFL,O_NONBLOCK)<0 || fcntl(0,F_SETFL,O_NONBLOCK)<0) return 5;
    if (pw_stream_connect(input,PW_DIRECTION_INPUT,PW_ID_ANY,
            PW_STREAM_FLAG_AUTOCONNECT|PW_STREAM_FLAG_MAP_BUFFERS|PW_STREAM_FLAG_DONT_RECONNECT,&fmt,1)<0 ||
        pw_stream_connect(output,PW_DIRECTION_OUTPUT,PW_ID_ANY,
            PW_STREAM_FLAG_MAP_BUFFERS,&fmt,1)<0) return 6;
    pw_loop_add_signal(l,SIGTERM,on_signal,NULL);
    struct spa_source *io = pw_loop_add_io(l,0,SPA_IO_IN|SPA_IO_HUP|SPA_IO_ERR,false,receive_pcm,NULL);
    ack_fd = atoi(argv[4]);
    struct spa_source *control = pw_loop_add_io(l,atoi(argv[3]),SPA_IO_IN|SPA_IO_HUP|SPA_IO_ERR,
                                                 false,boundary,NULL);
    if (!io || !control) return 7;
    pw_main_loop_run(loop);
    pw_loop_destroy_source(l,control);
    pw_loop_destroy_source(l,io);
    pw_stream_destroy(output);
    pw_stream_destroy(input);
    pw_main_loop_destroy(loop);
    pw_deinit();
    return 0;
}

