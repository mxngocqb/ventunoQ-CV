/* qnn.h: load a .dlc and run it on the NPU (QNN C API, HTP backend). Shared by all programs.
 *   model_open(&m, "x.dlc")      dlopen libQnnHtp.so → backend → device → context → load dlc → finalize, burst on
 *   model_input(&m, x)           float → input tensor buffer (quantized if the tensor is uint8)
 *   double ms = model_run(&m)    graphExecute 50 times, returns the median time (ms)
 *   model_output(&m, i, y)       output tensor i → float (dequantized)
 *   model_close(&m)              free context, device, backend
 * QNN stores quantization as  x = scale · (q + offset), i.e. offset = −zero_point. */
#include <assert.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "HTP/QnnHtpDevice.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

#define OK(x) do { if ((x) != QNN_SUCCESS) { fprintf(stderr, "error: %s\n", #x); exit(1); } } while (0)

typedef struct {
  QNN_INTERFACE_VER_TYPE q;
  Qnn_BackendHandle_t be;
  Qnn_DeviceHandle_t dev;
  Qnn_ContextHandle_t ctx;
  Qnn_GraphHandle_t g;
  Qnn_Tensor_t in, out[4];
  int n_out;
} Model;

static size_t num_elements(Qnn_Tensor_t* t) {
  size_t n = 1;
  for (uint32_t i = 0; i < t->v1.rank; i++) n *= t->v1.dimensions[i];
  return n;
}

static void alloc_buffer(Qnn_Tensor_t* t) {   /* uint8 → 1 byte, float32 → 4 bytes per element */
  t->v1.memType = QNN_TENSORMEMTYPE_RAW;
  t->v1.clientBuf.dataSize = num_elements(t) * (t->v1.dataType == QNN_DATATYPE_FLOAT_32 ? 4 : 1);
  t->v1.clientBuf.data = malloc(t->v1.clientBuf.dataSize);
}

static void set_burst(Model* m) {   /* NPU at max clock, no sleep between runs */
  QnnDevice_Infrastructure_t inf = NULL;
  OK(m->q.deviceGetInfrastructure(&inf));
  QnnHtpDevice_PerfInfrastructure_t p = ((QnnHtpDevice_Infrastructure_t*)inf)->perfInfra;
  uint32_t id;
  OK(p.createPowerConfigId(0, 0, &id));
  QnnHtpPerfInfrastructure_PowerConfig_t c = {.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3};
  QnnHtpPerfInfrastructure_DcvsV3_t* d = &c.dcvsV3Config;
  d->contextId = id;
  d->setDcvsEnable = 1, d->dcvsEnable = 0;
  d->setSleepDisable = 1, d->sleepDisable = 1;
  d->powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
  d->setBusParams = d->setCoreParams = 1;
  d->busVoltageCornerMin = d->busVoltageCornerTarget = d->busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  d->coreVoltageCornerMin = d->coreVoltageCornerTarget = d->coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  QnnHtpPerfInfrastructure_PowerConfig_t lat = {.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY,
                                                .rpcControlLatencyConfig = 100};     /* fast FastRPC response */
  QnnHtpPerfInfrastructure_PowerConfig_t pol = {.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME,
                                                .rpcPollingTimeConfig = 9999};       /* CPU polls instead of sleeping */
  const QnnHtpPerfInfrastructure_PowerConfig_t* ds[] = {&c, &lat, &pol, NULL};
  OK(p.setPowerConfig(id, ds));
}

static void log_errors(const char* f, QnnLog_Level_t l, uint64_t t, va_list a) {   /* print QNN errors, drop the rest */
  if (l == QNN_LOG_LEVEL_ERROR) vfprintf(stderr, f, a), fputc('\n', stderr);
}

static void model_open(Model* m, const char* dlc) {
  /* 1. HTP backend (NPU): get the function table */
  void* lib = dlopen("libQnnHtp.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); exit(1); }
  const QnnInterface_t** pv; uint32_t n;
  OK(((Qnn_ErrorHandle_t(*)(const QnnInterface_t***, uint32_t*))dlsym(lib, "QnnInterface_getProviders"))(&pv, &n));
  m->q = pv[0]->QNN_INTERFACE_VER_NAME;
  /* 2. backend → device → context; QNN log keeps errors only */
  Qnn_LogHandle_t log = NULL;   /* if logCreate fails (some older QNN), use the default log */
  if (m->q.logCreate(log_errors, QNN_LOG_LEVEL_ERROR, &log) != QNN_SUCCESS) log = NULL;
  OK(m->q.backendCreate(log, NULL, &m->be));
  OK(m->q.deviceCreate(log, NULL, &m->dev));
  OK(m->q.contextCreate(m->be, m->dev, NULL, &m->ctx));
  set_burst(m);
  /* 3. load the .dlc with QnnSystem, compose the graph, finalize */
  void* sl = dlopen("libQnnSystem.so", RTLD_NOW);
  if (!sl) { fprintf(stderr, "dlopen: %s\n", dlerror()); exit(1); }
  const QnnSystemInterface_t** sp;
  OK(((Qnn_ErrorHandle_t(*)(const QnnSystemInterface_t***, uint32_t*))dlsym(sl, "QnnSystemInterface_getProviders"))(&sp, &n));
  QNN_SYSTEM_INTERFACE_VER_TYPE s = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  QnnSystemDlc_Handle_t h; QnnSystemContext_GraphInfo_t* gs; uint32_t ng;
  OK(s.systemDlcCreateFromFile(NULL, dlc, &h));
  OK(s.systemDlcComposeGraphs(h, NULL, 0, m->be, m->ctx, *pv[0], QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, &gs, &ng));
  QnnSystemContext_GraphInfoV1_t* gi = &gs[0].graphInfoV1;
  OK(m->q.graphRetrieve(m->ctx, gi->graphName, &m->g));
  fflush(stdout);
  int fd = dup(1);
  dup2(open("/dev/null", O_WRONLY), 1);   /* HTP prints graph-compile logs to stdout: silence them */
  OK(m->q.graphFinalize(m->g, NULL, NULL));
  fflush(stdout), dup2(fd, 1), close(fd);
  /* 4. input/output tensors: copy descriptors, attach our own buffers */
  m->in = gi->graphInputs[0];
  alloc_buffer(&m->in);
  m->n_out = gi->numGraphOutputs;
  for (int i = 0; i < m->n_out; i++) m->out[i] = gi->graphOutputs[i], alloc_buffer(&m->out[i]);
}

static void model_input(Model* m, const float* x) {
  Qnn_TensorV1_t* t = &m->in.v1;
  size_t n = num_elements(&m->in);
  if (t->dataType == QNN_DATATYPE_FLOAT_32) { memcpy(t->clientBuf.data, x, n * 4); return; }
  float s = t->quantizeParams.scaleOffsetEncoding.scale;
  int o = t->quantizeParams.scaleOffsetEncoding.offset;
  for (size_t i = 0; i < n; i++) {   /* q = round(x / s) − offset, clamped to 0..255 */
    long q = lroundf(x[i] / s) - o;
    ((uint8_t*)t->clientBuf.data)[i] = q < 0 ? 0 : q > 255 ? 255 : q;
  }
}

static void model_output(Model* m, int k, float* y) {
  Qnn_TensorV1_t* t = &m->out[k].v1;
  size_t n = num_elements(&m->out[k]);
  if (t->dataType == QNN_DATATYPE_FLOAT_32) { memcpy(y, t->clientBuf.data, n * 4); return; }
  float s = t->quantizeParams.scaleOffsetEncoding.scale;
  int o = t->quantizeParams.scaleOffsetEncoding.offset;
  int quantized = t->dataType == QNN_DATATYPE_UFIXED_POINT_8;   /* DeepLab's mask is UINT_8: not quantized */
  for (size_t i = 0; i < n; i++) {   /* x = s · (q + offset) */
    uint8_t q = ((uint8_t*)t->clientBuf.data)[i];
    y[i] = quantized ? s * (q + o) : q;
  }
}

static int cmp(const void* a, const void* b) { return *(double*)a > *(double*)b ? 1 : -1; }

static double model_run(Model* m) {
  double t[50];
  for (int i = 0; i < 50; i++) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    OK(m->q.graphExecute(m->g, &m->in, 1, m->out, m->n_out, NULL, NULL));
    clock_gettime(CLOCK_MONOTONIC, &b);
    t[i] = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
  }
  qsort(t, 50, sizeof t[0], cmp);
  return t[25];
}

static void model_close(Model* m) {
  m->q.contextFree(m->ctx, NULL);
  m->q.deviceFree(m->dev);
  m->q.backendFree(m->be);
}
