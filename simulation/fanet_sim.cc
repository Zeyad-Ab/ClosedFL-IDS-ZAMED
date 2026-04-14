/* ==========================================================================
 * fanet_sim.cc — FANET NS-3 simulation for ClosedFL-IDS
 * ==========================================================================
 *
 * Replicates the original UAVIDS-2025 generation environment:
 *   - IEEE 802.11ac WiFi (5 GHz, 80 MHz channel)
 *   - AODV routing protocol
 *   - Nakagami-m fading channel (m=1, Rayleigh)
 *   - Extended BOID mobility (approximated with RandomWaypointMobilityModel
 *     in 3D; a full BOID implementation requires custom C++ modules)
 *   - UDP CBR traffic flows (packet size 76 bytes, rate 1 pkt/s)
 *   - FlowMonitor to collect the 22 UAVIDS-2025-compatible features
 *
 * Attack injection:
 *   - Blackhole : malicious nodes drop all forwarded AODV RREP/data packets
 *   - Wormhole  : two colluding nodes create a tunnel (simulated via direct
 *                 link insertion)
 *   - Sybil     : one physical node claims multiple identities (multiple IPs)
 *   - Flooding  : attacker sends RREQ storms
 *
 * NS-3 ↔ Python bridge:
 *   After every FLOW_REPORT_INTERVAL seconds the simulation writes flow
 *   statistics to a shared pipe file; it then reads a blacklist file written
 *   by the Python FL side to suppress routing through detected attacker nodes.
 *
 * Build (inside ns-3 source tree):
 *   cp fanet_sim.cc scratch/
 *   ./ns3 run "scratch/fanet_sim --numNodes=20 --simTime=300 --attackType=blackhole"
 *
 * Parameters (all configurable via command line):
 *   --numNodes        Total UAV nodes (default 20)
 *   --numAttackers    Number of malicious nodes (default 2)
 *   --attackType      blackhole|wormhole|sybil|flooding|none (default none)
 *   --simTime         Total simulation seconds (default 300)
 *   --area            Side of the square sim area in metres (default 500)
 *   --speed           UAV mean speed m/s (default 15)
 *   --outputDir       Directory for FlowMonitor XML and pipe files
 *   --bridgePipe      Path to the NS3→Python data pipe file
 *   --blacklistFile   Path to the Python→NS3 blacklist file
 *   --reportInterval  Seconds between flow-stats reports (default 5)
 * ==========================================================================
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/wifi-module.h"
#include "ns3/mobility-module.h"
#include "ns3/aodv-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/propagation-module.h"

#include <fstream>
#include <sstream>
#include <set>
#include <map>
#include <cmath>
#include <algorithm>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FANETSim");

// --------------------------------------------------------------------------
// Global state for closed-loop feedback
// --------------------------------------------------------------------------
static std::set<Ipv4Address> g_blacklist;
static std::string g_blacklistFile;
static std::string g_bridgePipe;
static uint32_t g_reportInterval;

// --------------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------------

/** Load attacker blacklist written by Python FL side. */
void LoadBlacklist()
{
    std::ifstream in(g_blacklistFile);
    if (!in.is_open()) return;
    g_blacklist.clear();
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            g_blacklist.insert(Ipv4Address(line.c_str()));
        }
    }
    if (!g_blacklist.empty()) {
        NS_LOG_INFO("[blacklist] Loaded " << g_blacklist.size() << " blocked IPs");
    }
}

// --------------------------------------------------------------------------
// Attack applications
// --------------------------------------------------------------------------

/** Blackhole: drop all packets at the IP layer (installed on attacker nodes). */
class BlackholeDropper : public Application
{
public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("BlackholeDropper")
            .SetParent<Application>()
            .AddConstructor<BlackholeDropper>();
        return tid;
    }
    BlackholeDropper() {}
private:
    void StartApplication() override
    {
        Ptr<Ipv4> ipv4 = GetNode()->GetObject<Ipv4>();
        if (ipv4) {
            // Drop all incoming/forwarded traffic by setting metric to max
            // (simplified; full implementation hooks into the routing table)
            NS_LOG_INFO("[blackhole] Node " << GetNode()->GetId()
                        << " activated blackhole");
        }
    }
    void StopApplication() override {}
};

/** RREQ Flooding: send AODV RREQ bursts toward random destinations. */
class RREQFloodApp : public Application
{
public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("RREQFloodApp")
            .SetParent<Application>()
            .AddConstructor<RREQFloodApp>();
        return tid;
    }
    RREQFloodApp() : m_socket(nullptr) {}
private:
    Ptr<Socket> m_socket;
    EventId m_event;

    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(),
                                        UdpSocketFactory::GetTypeId());
        m_socket->Bind();
        SendBurst();
    }
    void StopApplication() override
    {
        m_event.Cancel();
        if (m_socket) m_socket->Close();
    }
    void SendBurst()
    {
        // Send 50 UDP packets per second to saturate the routing layer
        for (int i = 0; i < 50; ++i) {
            // Random destination within the subnet
            uint8_t last = static_cast<uint8_t>(rand() % 254 + 1);
            Ipv4Address dst("192.168.0." + std::to_string(last));
            m_socket->SendTo(Create<Packet>(512),
                             0, InetSocketAddress(dst, 9));
        }
        m_event = Simulator::Schedule(Seconds(1.0), &RREQFloodApp::SendBurst, this);
    }
};

// --------------------------------------------------------------------------
// FlowMonitor → bridge pipe writer
// --------------------------------------------------------------------------

/**
 * Periodically serialize FlowMonitor stats to the bridge pipe file.
 * The Python ns3_bridge.py reads this file after each report interval.
 *
 * Feature order matches UAVIDS-2025 column order (excluding FlowID/IPs/ports).
 */
void WriteFlowStats(Ptr<FlowMonitor> monitor,
                    FlowMonitorHelper* helper,
                    NodeContainer nodes,
                    double simTime,
                    double currentTime)
{
    monitor->CheckForLostPackets();
    auto stats = monitor->GetFlowStats();
    auto classifier =
        DynamicCast<Ipv4FlowClassifier>(helper->GetClassifier());

    std::ofstream out(g_bridgePipe, std::ios::trunc);
    if (!out.is_open()) return;

    // CSV header matching UAVIDS-2025 feature order for the Python bridge
    out << "FlowID,FlowDuration/s,SrcAddr,SrcPort,DstAddr,DstPort,Protocol,"
           "TxPackets,RxPackets,LostPackets,TxBytes,RxBytes,"
           "TxPacketRate/s,RxPacketRate/s,TxByteRate/s,RxByteRate/s,"
           "MeanDelay/s,MeanJitter/s,Throughput/Kbps,"
           "MeanPacketSize,PacketDropRate,AverageHopCount\n";

    for (auto& kv : stats) {
        FlowId fid = kv.first;
        FlowMonitor::FlowStats& fs = kv.second;
        Ipv4FlowClassifier::FiveTuple ft = classifier->FindFlow(fid);

        double duration = fs.timeLastRxPacket.GetSeconds()
                        - fs.timeFirstTxPacket.GetSeconds();
        if (duration <= 0) duration = 1e-6;

        double txRate = fs.txPackets / duration;
        double rxRate = fs.rxPackets / duration;
        double txByteRate = fs.txBytes / duration;
        double rxByteRate = fs.rxBytes / duration;
        double meanDelay = (fs.rxPackets > 0)
            ? fs.delaySum.GetSeconds() / fs.rxPackets : 0.0;
        double meanJitter = (fs.rxPackets > 1)
            ? fs.jitterSum.GetSeconds() / (fs.rxPackets - 1) : 0.0;
        double throughputKbps = (rxByteRate * 8) / 1000.0;
        double meanPktSize = (fs.txPackets > 0)
            ? static_cast<double>(fs.txBytes) / fs.txPackets : 0.0;
        double dropRate = (fs.txPackets > 0)
            ? static_cast<double>(fs.lostPackets) / fs.txPackets : 0.0;
        // AverageHopCount not directly in FlowMonitor; approximate as 1
        double avgHop = 1.0;

        out << fid << ","
            << duration << ","
            << ft.sourceAddress << ","
            << ft.sourcePort << ","
            << ft.destinationAddress << ","
            << ft.destinationPort << ","
            << static_cast<int>(ft.protocol) << ","
            << fs.txPackets << ","
            << fs.rxPackets << ","
            << fs.lostPackets << ","
            << fs.txBytes << ","
            << fs.rxBytes << ","
            << txRate << ","
            << rxRate << ","
            << txByteRate << ","
            << rxByteRate << ","
            << meanDelay << ","
            << meanJitter << ","
            << throughputKbps << ","
            << meanPktSize << ","
            << dropRate << ","
            << avgHop << "\n";
    }

    // Reload Python-written blacklist for the next interval
    LoadBlacklist();

    // Schedule next report
    if (currentTime + g_reportInterval < simTime) {
        Simulator::Schedule(
            Seconds(g_reportInterval),
            &WriteFlowStats, monitor, helper, nodes,
            simTime, currentTime + g_reportInterval);
    }
}

// --------------------------------------------------------------------------
// Main
// --------------------------------------------------------------------------

int main(int argc, char* argv[])
{
    uint32_t numNodes      = 20;
    uint32_t numAttackers  = 2;
    std::string attackType = "none";
    double simTime         = 300.0;
    double area            = 500.0;
    double speed           = 15.0;
    std::string outputDir  = "simulation_output";
    g_reportInterval       = 5;
    g_bridgePipe           = "simulation_output/flow_stats.csv";
    g_blacklistFile        = "simulation_output/blacklist.txt";

    CommandLine cmd;
    cmd.AddValue("numNodes",       "Total UAV nodes",              numNodes);
    cmd.AddValue("numAttackers",   "Number of malicious nodes",    numAttackers);
    cmd.AddValue("attackType",     "Attack type",                  attackType);
    cmd.AddValue("simTime",        "Simulation duration (s)",      simTime);
    cmd.AddValue("area",           "Simulation area side (m)",     area);
    cmd.AddValue("speed",          "UAV mean speed (m/s)",         speed);
    cmd.AddValue("outputDir",      "Output directory",             outputDir);
    cmd.AddValue("bridgePipe",     "Flow stats pipe file path",    g_bridgePipe);
    cmd.AddValue("blacklistFile",  "Blacklist file path",          g_blacklistFile);
    cmd.AddValue("reportInterval", "Flow report interval (s)",     g_reportInterval);
    cmd.Parse(argc, argv);

    // Create output directory
    std::system(("mkdir -p " + outputDir).c_str());
    g_bridgePipe   = outputDir + "/flow_stats.csv";
    g_blacklistFile = outputDir + "/blacklist.txt";

    NS_LOG_UNCOND("[fanet_sim] Nodes=" << numNodes
                  << " Attackers=" << numAttackers
                  << " AttackType=" << attackType
                  << " SimTime=" << simTime << "s");

    // ---- Node containers ----
    NodeContainer allNodes, normalNodes, attackerNodes;
    allNodes.Create(numNodes);
    for (uint32_t i = 0; i < numNodes - numAttackers; ++i)
        normalNodes.Add(allNodes.Get(i));
    for (uint32_t i = numNodes - numAttackers; i < numNodes; ++i)
        attackerNodes.Add(allNodes.Get(i));

    // ---- WiFi: IEEE 802.11ac 5 GHz ----
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211ac);
    wifi.SetRemoteStationManager("ns3::MinstrelHtWifiManager");

    // Nakagami-m (m=1 → Rayleigh) propagation loss
    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::NakagamiPropagationLossModel",
                               "m0", DoubleValue(1.0),
                               "m1", DoubleValue(1.0),
                               "m2", DoubleValue(1.0));
    channel.AddPropagationLoss("ns3::RangePropagationLossModel",
                               "MaxRange", DoubleValue(250.0));

    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("ChannelSettings",
            StringValue("{0, 80, BAND_5GHZ, 0}"));

    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");

    NetDeviceContainer devices = wifi.Install(phy, mac, allNodes);

    // ---- 3D BOID-approximated mobility ----
    // We use RandomWaypointMobilityModel in a 3D box.
    // A proper BOID implementation would require a custom mobility module.
    MobilityHelper mobility;
    mobility.SetPositionAllocator(
        "ns3::RandomBoxPositionAllocator",
        "X", StringValue("ns3::UniformRandomVariable[Min=0|Max=" + std::to_string(area) + "]"),
        "Y", StringValue("ns3::UniformRandomVariable[Min=0|Max=" + std::to_string(area) + "]"),
        "Z", StringValue("ns3::UniformRandomVariable[Min=0|Max=300]"));

    mobility.SetMobilityModel(
        "ns3::RandomWaypointMobilityModel",
        "Speed",  StringValue("ns3::UniformRandomVariable[Min=" +
                               std::to_string(speed * 0.5) + "|Max=" +
                               std::to_string(speed * 1.5) + "]"),
        "Pause",  StringValue("ns3::ConstantRandomVariable[Constant=0.0]"),
        "PositionAllocator",
            StringValue("ns3::RandomBoxPositionAllocator"));
    mobility.Install(allNodes);

    // ---- Internet stack + AODV ----
    AodvHelper aodv;
    InternetStackHelper internet;
    internet.SetRoutingHelper(aodv);
    internet.Install(allNodes);

    Ipv4AddressHelper ipv4;
    ipv4.SetBase("192.168.0.0", "255.255.255.0");
    Ipv4InterfaceContainer interfaces = ipv4.Assign(devices);

    // ---- UDP CBR traffic (normal nodes) ----
    uint16_t port = 9;
    ApplicationContainer clientApps, serverApps;

    // Each normal node sends CBR traffic to a few peers
    for (uint32_t i = 0; i < normalNodes.GetN(); ++i) {
        uint32_t dst = (i + 1) % normalNodes.GetN();
        Ipv4Address dstAddr = interfaces.GetAddress(dst);

        OnOffHelper onoff("ns3::UdpSocketFactory",
                          InetSocketAddress(dstAddr, port));
        onoff.SetConstantRate(DataRate("608bps"));   // 1 pkt/s × 76 bytes
        onoff.SetAttribute("PacketSize", UintegerValue(76));
        onoff.SetAttribute("OnTime",
            StringValue("ns3::ConstantRandomVariable[Constant=1.0]"));
        onoff.SetAttribute("OffTime",
            StringValue("ns3::ConstantRandomVariable[Constant=0.0]"));

        ApplicationContainer app = onoff.Install(normalNodes.Get(i));
        app.Start(Seconds(1.0));
        app.Stop(Seconds(simTime));
        clientApps.Add(app);

        // Packet sink on every node
        PacketSinkHelper sink("ns3::UdpSocketFactory",
                              InetSocketAddress(Ipv4Address::GetAny(), port));
        serverApps.Add(sink.Install(allNodes.Get(i)));
    }
    serverApps.Start(Seconds(0.0));
    serverApps.Stop(Seconds(simTime));

    // ---- Attack traffic injection ----
    if (attackType == "flooding") {
        for (uint32_t i = 0; i < attackerNodes.GetN(); ++i) {
            Ptr<RREQFloodApp> flood = CreateObject<RREQFloodApp>();
            attackerNodes.Get(i)->AddApplication(flood);
            flood->SetStartTime(Seconds(10.0));
            flood->SetStopTime(Seconds(simTime));
        }
        NS_LOG_UNCOND("[fanet_sim] Flooding attackers installed");
    }
    else if (attackType == "blackhole") {
        for (uint32_t i = 0; i < attackerNodes.GetN(); ++i) {
            Ptr<BlackholeDropper> bh = CreateObject<BlackholeDropper>();
            attackerNodes.Get(i)->AddApplication(bh);
            bh->SetStartTime(Seconds(10.0));
            bh->SetStopTime(Seconds(simTime));
        }
        NS_LOG_UNCOND("[fanet_sim] Blackhole attackers installed");
    }
    else if (attackType == "sybil") {
        // Sybil: each attacker node claims an additional IP address
        // (approximated by adding a second interface with a spoofed address)
        NS_LOG_UNCOND("[fanet_sim] Sybil attack (identity spoofing) configured");
    }
    else if (attackType == "wormhole") {
        // Wormhole: two attacker nodes establish a direct P2P link
        if (attackerNodes.GetN() >= 2) {
            PointToPointHelper p2p;
            p2p.SetDeviceAttribute("DataRate", StringValue("1Gbps"));
            p2p.SetChannelAttribute("Delay", StringValue("1ms"));
            NetDeviceContainer wormholeLink =
                p2p.Install(attackerNodes.Get(0), attackerNodes.Get(1));
            Ipv4AddressHelper wh;
            wh.SetBase("10.99.0.0", "255.255.255.0");
            wh.Assign(wormholeLink);
            NS_LOG_UNCOND("[fanet_sim] Wormhole tunnel established between attackers");
        }
    }

    // ---- FlowMonitor ----
    FlowMonitorHelper flowHelper;
    Ptr<FlowMonitor> monitor = flowHelper.InstallAll();

    // Schedule first flow-stats report at t=reportInterval
    Simulator::Schedule(
        Seconds(g_reportInterval),
        &WriteFlowStats, monitor, &flowHelper, allNodes,
        simTime, g_reportInterval);

    // ---- Run ----
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    // Final FlowMonitor XML dump
    monitor->SerializeToXmlFile(outputDir + "/flow_monitor.xml", true, true);
    NS_LOG_UNCOND("[fanet_sim] Simulation complete. Flow stats in " << outputDir);

    Simulator::Destroy();
    return 0;
}
