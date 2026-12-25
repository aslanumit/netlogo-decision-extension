enablePlugins(org.nlogo.build.NetLogoExtension)

name := "decision"
version := "0.1.0"
isSnapshot := true

javacOptions ++= Seq("-g", "-deprecation", "-Xlint:all", "-Xlint:-serial", "-Xlint:-path", "-Werror", "-encoding", "us-ascii", "--release", "17")

scalaVersion := "3.7.0"
scalacOptions ++= Seq("-deprecation", "-unchecked", "-Xfatal-warnings", "-feature", "-encoding", "us-ascii", "-release", "17")

netLogoVersion      := "7.1.0-alpha1"
netLogoClassManager := "decision.DecisionExtension"
netLogoExtName      := "decision"
resolvers += "netlogo-extension-plugin" at "https://dl.cloudsmith.io/public/netlogo/netlogo-extension-plugin/maven/"

libraryDependencies += "com.eclipsesource.minimal-json" % "minimal-json" % "0.9.5"

netLogoZipExtras ++= Seq(
  baseDirectory.value / "demo",
  baseDirectory.value / "README.md",
  baseDirectory.value / "LICENSE",
  baseDirectory.value / "LICENSE-minimal-json"
)
