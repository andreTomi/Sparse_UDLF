#include <iostream>
#include <map>
#include <string>

#include "Config.hpp"
#include "ConfigParser.hpp"
#include "ConfigProvider.hpp"
#include "DataLoader.hpp"
#include "Logger.hpp"
#include "MethodFactory.hpp"
#include "Type.hpp"
#include "Validator.hpp"

int main(int argc, char *argv[]) {
  std::string configFilePath;
  if (argc != 2) {
    configFilePath = "config.ini";  // default filename
  } else {
    configFilePath = argv[1];
  }

  try {
    std::map<std::string, Type::ParamTypeVariants> configData = ConfigParser::parseConfigFile(configFilePath);
    ConfigProvider::getInstance().initialize(configData);
    const auto &config = ConfigProvider::getInstance().getConfig();
    DataLoader::getInstance().initialize();
    Logger::getInstance().initialize();

    std::string methodName = config.method;
    std::cout.flush();
    std::cout << "Running Method: " << methodName << std::endl;

    auto method = MethodFactory::createMethod(methodName);
    method->run();

    method.reset();  // Clean up the method instance
    std::cout << "\nExecution Completed!" << std::endl;
  } catch (const std::exception &e) {
    // Fix #6 (also Main path): a failure must be visible to scripts via the
    // exit code (previously every error still returned 0).
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  } catch (...) {
    std::cerr << "Error: unknown exception" << std::endl;
    return 1;
  }

  return 0;
}
