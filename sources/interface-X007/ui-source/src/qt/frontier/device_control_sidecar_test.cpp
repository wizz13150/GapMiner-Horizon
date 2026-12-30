#include "device_control_sidecar.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSet>
#include <QTemporaryDir>

#include <cstdlib>
#include <iostream>

namespace {

using namespace FrontierDeviceControlSidecar;

[[noreturn]] void CheckFailed(const char* expression, int line)
{
    std::cerr << "CHECK failed at line " << line << ": " << expression << '\n';
    std::abort();
}

#define CHECK(condition) \
    do { \
        if (!(condition)) CheckFailed(#condition, __LINE__); \
    } while (false)

QJsonObject ResponseObject(const QString& status, const QString& detail)
{
    return QJsonObject{
        {QStringLiteral("schema"), QLatin1String(RESPONSE_SCHEMA)},
        {QStringLiteral("request_id"), QStringLiteral("ui-123_1")},
        {QStringLiteral("device_id"), QStringLiteral("GPU-fabric:0")},
        {QStringLiteral("status"), status},
        {QStringLiteral("detail"), detail},
        {QStringLiteral("budget_kind"), QStringLiteral("gpu_power_work_share")},
        {QStringLiteral("enabled"), false},
        {QStringLiteral("budget_percent"), 65},
        {QStringLiteral("process_id"), QJsonValue::Null},
        {QStringLiteral("telemetry_observed_utc"),
         status == QLatin1String("applied")
             ? QJsonValue(QStringLiteral("2026-08-09T19:42:18.000Z"))
             : QJsonValue(QJsonValue::Null)},
    };
}

QByteArray Encode(const QJsonObject& object)
{
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}

QByteArray ReadAll(const QString& path)
{
    QFile file(path);
    CHECK(file.open(QIODevice::ReadOnly));
    return file.readAll();
}

void WriteAll(const QString& path, const QByteArray& bytes)
{
    QFile file(path);
    CHECK(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
    CHECK(file.write(bytes) == bytes.size());
}

} // namespace

int main(int argc, char** argv)
{
    QCoreApplication application(argc, argv);
    QTemporaryDir temporaryDirectory;
    CHECK(temporaryDirectory.isValid());

    Request request;
    request.requestId = QStringLiteral("ui-123_1");
    request.deviceId = QStringLiteral("GPU-fabric:0");
    request.budgetKind = QStringLiteral("gpu_power_work_share");
    request.enabled = false;
    request.budgetPercent = 65;
    request.requestedUtc = QDateTime::fromString(
        QStringLiteral("2026-08-09T19:42:17Z"), Qt::ISODate);

    QString error;
    CHECK(WriteRequestCreateOnly(temporaryDirectory.path(), request, error));
    CHECK(error.isEmpty());

    const QString requestPath = QDir(temporaryDirectory.path()).filePath(
        QStringLiteral("ui-123_1.request.json"));
    const QByteArray firstBytes = ReadAll(requestPath);
    const QJsonDocument requestDocument = QJsonDocument::fromJson(firstBytes);
    CHECK(requestDocument.isObject());
    const QJsonObject requestObject = requestDocument.object();
    const QSet<QString> exactRequestKeys{
        QStringLiteral("schema"),
        QStringLiteral("request_id"),
        QStringLiteral("device_id"),
        QStringLiteral("budget_kind"),
        QStringLiteral("enabled"),
        QStringLiteral("budget_percent"),
        QStringLiteral("requested_utc"),
        QStringLiteral("status"),
        QStringLiteral("requires_backend_handler"),
    };
    QSet<QString> actualRequestKeys;
    for (auto it = requestObject.constBegin(); it != requestObject.constEnd(); ++it) {
        actualRequestKeys.insert(it.key());
    }
    CHECK(actualRequestKeys == exactRequestKeys);
    CHECK(requestObject.value(QStringLiteral("schema")).toString() ==
          QLatin1String(REQUEST_SCHEMA));
    CHECK(requestObject.value(QStringLiteral("request_id")).toString() == request.requestId);
    CHECK(requestObject.value(QStringLiteral("device_id")).toString() == request.deviceId);
    CHECK(requestObject.value(QStringLiteral("budget_kind")).toString() == request.budgetKind);
    CHECK(!requestObject.value(QStringLiteral("enabled")).toBool());
    CHECK(requestObject.value(QStringLiteral("budget_percent")).toInt() == 65);
    CHECK(requestObject.value(QStringLiteral("requested_utc")).toString() ==
          QStringLiteral("2026-08-09T19:42:17.000Z"));
    CHECK(requestObject.value(QStringLiteral("status")).toString() ==
          QStringLiteral("pending"));
    CHECK(requestObject.value(QStringLiteral("requires_backend_handler")).isBool());
    CHECK(requestObject.value(QStringLiteral("requires_backend_handler")).toBool());

    Request duplicate = request;
    duplicate.budgetPercent = 100;
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), duplicate, error));
    CHECK(!error.isEmpty());
    CHECK(ReadAll(requestPath) == firstBytes);

    Request invalid = request;
    invalid.requestId = QStringLiteral("../escape");
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));
    invalid.requestId = QStringLiteral("final-newline\n");
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));
    invalid = request;
    invalid.requestId = QStringLiteral("empty-device");
    invalid.deviceId.clear();
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));
    invalid = request;
    invalid.requestId = QStringLiteral("budget-low");
    invalid.budgetPercent = 4;
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));
    invalid.requestId = QStringLiteral("budget-high");
    invalid.budgetPercent = 101;
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));
    invalid = request;
    invalid.requestId = QStringLiteral("budget-kind");
    invalid.budgetKind = QStringLiteral("gpu_watts");
    CHECK(!WriteRequestCreateOnly(temporaryDirectory.path(), invalid, error));

    const std::optional<Response> applied = ParseResponse(
        Encode(ResponseObject(QStringLiteral("applied"), QStringLiteral("accepted"))),
        request, error);
    CHECK(applied.has_value());
    CHECK(error.isEmpty());
    CHECK(applied->applied());
    CHECK(applied->detail == QStringLiteral("accepted"));
    CHECK(!applied->processId.has_value());
    CHECK(applied->telemetryObservedUtc.has_value());

    Request enabledRequest = request;
    enabledRequest.enabled = true;
    QJsonObject enabledWithoutPid = ResponseObject(
        QStringLiteral("applied"), QStringLiteral("missing PID"));
    enabledWithoutPid.insert(QStringLiteral("enabled"), true);
    CHECK(!ParseResponse(Encode(enabledWithoutPid), enabledRequest, error).has_value());
    enabledWithoutPid.insert(QStringLiteral("process_id"), 4242);
    const auto enabledApplied = ParseResponse(Encode(enabledWithoutPid), enabledRequest, error);
    CHECK(enabledApplied.has_value());
    CHECK(enabledApplied->processId == 4242);

    const QJsonObject rejectedObject = ResponseObject(
        QStringLiteral("rejected"), QStringLiteral("backend policy refused request"));
    const QString responsePath = QDir(temporaryDirectory.path()).filePath(
        QStringLiteral("ui-123_1.response.json"));
    WriteAll(responsePath, Encode(rejectedObject));
    const std::optional<Response> rejected = ReadResponse(responsePath, request, error);
    CHECK(rejected.has_value());
    CHECK(error.isEmpty());
    CHECK(!rejected->applied());
    CHECK(rejected->status == QStringLiteral("rejected"));
    CHECK(rejected->detail == QStringLiteral("backend policy refused request"));

    QJsonObject mismatchedRequest = ResponseObject(
        QStringLiteral("applied"), QStringLiteral("wrong request"));
    mismatchedRequest.insert(QStringLiteral("request_id"), QStringLiteral("ui-elsewhere"));
    CHECK(!ParseResponse(Encode(mismatchedRequest), request, error).has_value());
    CHECK(!error.isEmpty());

    QJsonObject mismatchedDevice = ResponseObject(
        QStringLiteral("applied"), QStringLiteral("wrong device"));
    mismatchedDevice.insert(QStringLiteral("device_id"), QStringLiteral("GPU-other"));
    CHECK(!ParseResponse(Encode(mismatchedDevice), request, error).has_value());
    CHECK(!error.isEmpty());

    QJsonObject extraKey = ResponseObject(
        QStringLiteral("applied"), QStringLiteral("extra field"));
    extraKey.insert(QStringLiteral("unexpected"), true);
    CHECK(!ParseResponse(Encode(extraKey), request, error).has_value());
    CHECK(!error.isEmpty());

    const QByteArray duplicateKeyResponse = QByteArrayLiteral(
        R"({"schema":"gapcoin-frontier-device-control-response-v1","request_id":"ui-123_1","request_id":"ui-123_1","device_id":"GPU-fabric:0","status":"applied","detail":"duplicate"})");
    CHECK(!ParseResponse(duplicateKeyResponse, request, error).has_value());
    CHECK(!error.isEmpty());

    QJsonObject forgedApplied = ResponseObject(
        QStringLiteral("applied"), QStringLiteral("no telemetry"));
    forgedApplied.insert(QStringLiteral("telemetry_observed_utc"), QJsonValue::Null);
    CHECK(!ParseResponse(Encode(forgedApplied), request, error).has_value());
    CHECK(!error.isEmpty());

    QJsonObject invalidStatus = ResponseObject(
        QStringLiteral("pending"), QStringLiteral("not terminal"));
    CHECK(!ParseResponse(Encode(invalidStatus), request, error).has_value());
    CHECK(!error.isEmpty());

    const QString oversizedPath = QDir(temporaryDirectory.path()).filePath(
        QStringLiteral("oversized.response.json"));
    WriteAll(oversizedPath, QByteArray(MAX_RESPONSE_BYTES + 1, 'x'));
    CHECK(!ReadResponse(oversizedPath, request, error).has_value());
    CHECK(!error.isEmpty());

    std::cout << "DEVICE_CONTROL_CREATE_ONLY_NO_OVERWRITE EXACT_PENDING_JSON "
                 "APPLIED_REJECTED_IDENTITY_BOUND_READ PASS\n";
    return 0;
}
