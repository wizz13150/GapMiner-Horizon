#pragma once
#include <iterator>
#include <QString>

// Root-qualified S6 production identities. Additive: no legacy pin is replaced
// and no unchecked/custom payload bypass is introduced.
namespace GoldenS6Identity {
inline constexpr auto Engine="bec77a6ff56452edceb0b9536e4ea1498979a00e4c319a5e36ea7c4219ed99a9";
inline constexpr auto Cuda="7a8260bc539c1b018089e7942b0ae3c0ec3cdaf867950c98920eb225f7e90d01";
inline constexpr auto Crt="edb8beb6cc6b347b6a62820858482915623a5cce6d55a2bb7024c38aeba0574e";
// Isolated X006 canary pin. Only this exact built payload is additionally allowed.
inline constexpr auto CrosscoinX006Cuda="9ba7d96561edfb9296b79bb961e1e0ac29ef486f7d0681deb1fa71b7723ed7e8";
inline constexpr auto CrosscoinX008Engine="816f1b8c43135b788e6ea26cdb91dfdb33f895b655cb577ee600b90481101733";
// Engine of every shift (14 to 1024), September 2026.
inline constexpr auto EveryShiftEngine="95f34fee22442256cac31744aae0b4f2409695d567765417be55d3b88864cb49";
inline constexpr auto EveryShiftCuda="8aad88cea5ed4858b483b258dae8585ad1b1fb67fa7c2b269c32001777d85c53";
// Engines of each number width (288 to 1280 bits), September 2026.
inline constexpr const char* WidthEngines[]={"3031818e958c45b6c09fd80ae833239226ee2c47b3be598be17196806e184162","9b6a9d5e2efc865c6288cc1b9f43535e58a662f0ed6cf3ba16bbd9061ce33424","f0d0748dce414371718eb63a76d8685d37d076f5d4f3cdcc0dad78f5cb3c7ebb"};
inline constexpr const char* WidthCudas[]={"34f108ad0650bf1c97155cf7291be24b9b888cbddf7d6d97c640ecbb8c061758","168b672d7d0db43ce1a9043dd0938c40cda43fa6c73a79b5702cf68a1b4c09d6","05cbc38c18f5a770ce71ea428ef08bf037e9f1cb2cd0d46c66ab530e54f9fcf1","321c3e285ad1c735dfba87b54cdadd271556195d21c2f4e8b207aecffb8ee045","f999d03e7e6e6de0e6b0a44625acb88ac052f0a83c6a4994c400eb130046c73f","cb6cacb898c03eb357e00aa83e646449e4e405b772bc129bf1a02e88751f028f","ee3b33d888822b35f3545f84c8b14601280e35c6c24503cfb4ecfcf5a4d9ed34","ca3233807d247424e7b511d165f1298ed10ba0fd37015ea2b2a6576d3586364b","af3a0ae28023991e7fb166829e1ad4446e306a41fa98debed5ae2375c16d7d13"};
inline bool listed(const QString& sha,const char* const* first,const char* const* last){for(;first!=last;++first) if(sha.compare(QLatin1String(*first),Qt::CaseInsensitive)==0) return true; return false;}
inline bool engine(const QString& sha){return listed(sha,std::begin(WidthEngines),std::end(WidthEngines)) || sha.compare(QLatin1String(EveryShiftEngine),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(Engine),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(CrosscoinX008Engine),Qt::CaseInsensitive)==0;}
inline constexpr auto CrosscoinX009Cuda="671ef28a29069ea8cc0774e004459f7070c75914f4f8d6e3ccaf186d51fb3fdd";
inline constexpr auto CrosscoinX010Cuda="8d8230ea8ff5ee26e574f76282525c7d06892d8cb6b88d09a15d5e6f6f55b000";
inline bool cuda(const QString& sha){return listed(sha,std::begin(WidthCudas),std::end(WidthCudas)) || sha.compare(QLatin1String(EveryShiftCuda),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(Cuda),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(CrosscoinX006Cuda),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(CrosscoinX009Cuda),Qt::CaseInsensitive)==0 || sha.compare(QLatin1String(CrosscoinX010Cuda),Qt::CaseInsensitive)==0;}
inline bool crt(const QString& sha){return sha.compare(QLatin1String(Crt),Qt::CaseInsensitive)==0;}
}
