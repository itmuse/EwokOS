all: 
	mkdir -p build
	cd drivers/himaxd; $(MAKE)
	$(MAKE) -C drivers/platform_touch
	cd drivers/rtc; $(MAKE)
	cd drivers/powerd; $(MAKE)

clean:	
	cd drivers/himaxd; $(MAKE) clean
	$(MAKE) -C drivers/platform_touch clean
	cd drivers/rtc; $(MAKE) clean
	cd drivers/powerd; $(MAKE) clean
	rm -fr build
