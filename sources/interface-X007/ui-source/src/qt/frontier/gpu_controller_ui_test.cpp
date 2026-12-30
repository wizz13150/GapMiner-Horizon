#include "gpu_controller_ui.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <cstdlib>
#include <iostream>

namespace {

using namespace FrontierGpuControllerUi;

[[noreturn]] void CheckFailed(const char* expression, int line)
{
    std::cerr << "CHECK failed at line " << line << ": " << expression << '\n';
    std::abort();
}

#define CHECK(condition) \
    do { \
        if (!(condition)) CheckFailed(#condition, __LINE__); \
    } while (false)

const QString GPU3060 = QStringLiteral("GPU-00000000-0000-0000-0000-000000000306");
const QString GPU3090 = QStringLiteral("GPU-00000000-0000-0000-0000-000000000309");

void WriteBytes(const QString& path, const QByteArray& bytes)
{
    QFile file(path);
    CHECK(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
    CHECK(file.write(bytes) == bytes.size());
    CHECK(file.flush());
}

void WriteJson(const QString& path, const QJsonObject& object)
{
    WriteBytes(path, QJsonDocument(object).toJson(QJsonDocument::Compact));
}

QJsonObject ConfigObject()
{
    return QJsonObject{
        {QStringLiteral("schema"), QLatin1String(CONFIG_SCHEMA)},
        {QStringLiteral("state_dir"), QStringLiteral("state")},
        {QStringLiteral("telemetry_path"), QStringLiteral("telemetry.jsonl")},
        {QStringLiteral("temperature"), QJsonObject{
            {QStringLiteral("lower_c"), 82.0},
            {QStringLiteral("upper_c"), 84.0}}},
        {QStringLiteral("live_mutations"), false},
        {QStringLiteral("restore_on_exit"), true},
        {QStringLiteral("owner_required"), true},
        {QStringLiteral("devices"), QJsonArray{
            QJsonObject{{QStringLiteral("uuid"), GPU3060},
                         {QStringLiteral("enabled"), true}},
            QJsonObject{{QStringLiteral("uuid"), GPU3090},
                         {QStringLiteral("enabled"), false}}}},
    };
}

QJsonObject StateObject()
{
    return QJsonObject{
        {QStringLiteral("schema"), QLatin1String(STATE_SCHEMA)},
        {QStringLiteral("devices"), QJsonObject{
            {GPU3060, QJsonObject{
                {QStringLiteral("mode"), QStringLiteral("throttled")},
                {QStringLiteral("last_observed"), QJsonObject{
                    {QStringLiteral("temperature_c"), 83.0}}},
                {QStringLiteral("restored_utc"), QStringLiteral("2026-08-25T10:00:00Z")}}}}},
    };
}

QByteArray TelemetryBytes(bool liveMutation)
{
    const QJsonObject telemetry{
        {QStringLiteral("schema"), QLatin1String(TELEMETRY_SCHEMA)},
        {QStringLiteral("event"), QStringLiteral("telemetry")},
        {QStringLiteral("controller_live_mutations"), liveMutation},
        {QStringLiteral("uuid"), GPU3060},
        {QStringLiteral("observed_utc"), QStringLiteral("2026-08-25T10:00:00Z")},
        {QStringLiteral("mode"), QStringLiteral("throttled")},
        {QStringLiteral("enabled"), true},
        {QStringLiteral("ownership_verified"), true},
        {QStringLiteral("ownership_detail"), QStringLiteral("exact UUID process ownership verified")},
        {QStringLiteral("device"), QJsonObject{{QStringLiteral("temperature_c"), 83.0}}},
        {QStringLiteral("actions"), QJsonArray{
            QJsonObject{{QStringLiteral("action"), QStringLiteral("work_percent")},
                         {QStringLiteral("verified"), false},
                         {QStringLiteral("detail"), QStringLiteral("live mutations disabled; action is planned only")}}}},
    };
    const QJsonObject restore{
        {QStringLiteral("schema"), QLatin1String(TELEMETRY_SCHEMA)},
        {QStringLiteral("event"), QStringLiteral("restore")},
        {QStringLiteral("controller_live_mutations"), liveMutation},
        {QStringLiteral("uuid"), GPU3060},
        {QStringLiteral("observed_utc"), QStringLiteral("2026-08-25T10:01:00Z")},
        {QStringLiteral("reason"), QStringLiteral("controller close")},
        {QStringLiteral("actions"), QJsonArray{
            QJsonObject{{QStringLiteral("action"), QStringLiteral("power_limit_w")},
                         {QStringLiteral("verified"), true},
                         {QStringLiteral("detail"), QStringLiteral("restore read-back verified")}}}},
    };
    return QJsonDocument(telemetry).toJson(QJsonDocument::Compact) + '\n' +
        QJsonDocument(restore).toJson(QJsonDocument::Compact) + '\n';
}

} // namespace

int main(int argc, char** argv)
{
    Q_UNUSED(argc);
    Q_UNUSED(argv);
    QTemporaryDir temporaryDirectory;
    CHECK(temporaryDirectory.isValid());
    const QString configPath = QDir(temporaryDirectory.path()).filePath(QStringLiteral("controller.json"));

    WriteJson(configPath, ConfigObject());
    Snapshot snapshot;
    QString error;
    CHECK(LoadSnapshot(configPath, snapshot, error));
    CHECK(snapshot.configured);
    CHECK(snapshot.configValid);
    CHECK(snapshot.dryRunExplicit);
    CHECK(snapshot.lowerC == 82.0 && snapshot.upperC == 84.0);
    CHECK(snapshot.devices.value(GPU3060).enabled);
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("DRY-RUN EXPLICIT")));
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("FAIL-CLOSED")));
    CHECK(error.contains(QStringLiteral("state unavailable")));

    const QString stateDirectory = QDir(temporaryDirectory.path()).filePath(QStringLiteral("state"));
    CHECK(QDir().mkpath(stateDirectory));
    WriteJson(QDir(stateDirectory).filePath(QStringLiteral("controller-state.json")), StateObject());
    WriteBytes(QDir(stateDirectory).filePath(QStringLiteral("telemetry.jsonl")), TelemetryBytes(false));

    CHECK(LoadSnapshot(configPath, snapshot, error));
    CHECK(snapshot.configValid);
    CHECK(snapshot.stateAvailable);
    CHECK(snapshot.telemetryAvailable);
    CHECK(!snapshot.liveMutationViolation);
    CHECK(snapshot.devices.value(GPU3060).ownershipVerified);
    CHECK(snapshot.devices.value(GPU3060).readbackObserved);
    CHECK(snapshot.devices.value(GPU3060).restoreVerified);
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("OWNERSHIP VERIFIED")));
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("READBACK DRY-RUN/NO WRITE")));
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("RESTORE VERIFIED")));
    CHECK(snapshot.deviceSummary(GPU3060).contains(QStringLiteral("UUID %1").arg(GPU3060)));
    CHECK(snapshot.deviceSummary(GPU3060).contains(QStringLiteral("DRY-RUN")));
    CHECK(snapshot.deviceSummary(GPU3060).contains(QStringLiteral("OWNERSHIP VERIFIED")));
    CHECK(snapshot.deviceSummary(GPU3090).contains(QStringLiteral("· DISABLED")));
    CHECK(snapshot.deviceSummary(QStringLiteral("GPU-unknown"))
              .contains(QStringLiteral("UUID NOT CONFIGURED")));

    const QByteArray duplicateConfig = QByteArrayLiteral(
        R"({"schema":"gapminer-gpu-controller-config-v1","schema":"gapminer-gpu-controller-config-v1","live_mutations":false,"devices":[]})");
    WriteBytes(configPath, duplicateConfig);
    CHECK(!LoadSnapshot(configPath, snapshot, error));
    CHECK(!snapshot.configValid);
    CHECK(error.contains(QStringLiteral("duplicate")));

    QJsonObject invalidLive = ConfigObject();
    invalidLive.insert(QStringLiteral("live_mutations"), true);
    WriteJson(configPath, invalidLive);
    CHECK(!LoadSnapshot(configPath, snapshot, error));
    CHECK(error.contains(QStringLiteral("explicitly false")));

    QJsonObject invalidTemperature = ConfigObject();
    invalidTemperature.insert(QStringLiteral("temperature"), QJsonObject{
        {QStringLiteral("lower_c"), 81.0}, {QStringLiteral("upper_c"), 84.0}});
    WriteJson(configPath, invalidTemperature);
    CHECK(!LoadSnapshot(configPath, snapshot, error));
    CHECK(error.contains(QStringLiteral("82")));

    WriteJson(configPath, ConfigObject());
    WriteBytes(QDir(stateDirectory).filePath(QStringLiteral("telemetry.jsonl")), TelemetryBytes(true));
    CHECK(LoadSnapshot(configPath, snapshot, error));
    CHECK(snapshot.liveMutationViolation);
    CHECK(snapshot.controllerSummary().contains(QStringLiteral("DRY-RUN VIOLATION")));
    CHECK(snapshot.deviceSummary(GPU3060).contains(QStringLiteral("FAIL-CLOSED")));

    const Snapshot disabled = DisabledSnapshot();
    CHECK(!disabled.configured);
    CHECK(disabled.controllerSummary().contains(QStringLiteral("OPTIONAL")));

    std::cout << "GPU_CONTROLLER_UI_CONFIG_UUID_82_84_DRYRUN_OWNERSHIP_READBACK_RESTORE_FAILCLOSED PASS\n";
    return 0;
}
